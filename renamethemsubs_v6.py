#!/usr/bin/env python3
"""Match subtitle files to videos by season/episode and rename them safely.

Running without options scans the current directory, prints a preview, and asks
for confirmation.  Use --dry-run for a non-interactive preview or --yes to
apply the changes without the confirmation prompt.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VIDEO_EXTENSIONS = {".mkv", ".mp4", ".avi", ".mov", ".m4v", ".wmv", ".webm", ".ts"}
SUBTITLE_EXTENSIONS = {".srt", ".ass", ".ssa", ".vtt", ".sub", ".idx", ".sup"}

# The patterns are ordered from most explicit to least explicit.  This keeps
# values such as 1080p, x265, 10bit, years, and release-group numbers from being
# mistaken for episode numbers.
EPISODE_PATTERNS = (
    # "x" is accepted as an episode separator as well, covering releases that
    # write SxxExx as SxxXxx, for example "Show.S1X01.720p.HDTV.x264-PeN.srt".
    re.compile(
        r"(?ix)(?:^|[^a-z0-9])s(?:eason)?[ ._-]*(?P<season>\d{1,2})"
        r"[ ._-]*(?:e(?:p(?:isode)?)?|x)[ ._-]*(?P<episode>\d{1,4})(?:v\d+)?"
        r"(?=$|[^a-z0-9])"
    ),
    re.compile(
        r"(?ix)(?:^|[^a-z0-9])season[ ._-]*(?P<season>\d{1,2})"
        r"[ ._-]+(?:episode|ep|e)[ ._-]*(?P<episode>\d{1,4})(?:v\d+)?"
        r"(?=$|[^a-z0-9])"
    ),
    # The (?<=s) alternative lets "S1X01" match even though a letter precedes
    # the season digits; plain "1x02" still matches via the normal boundary.
    re.compile(
        r"(?ix)(?:^|[^a-z0-9]|(?<=s))(?P<season>\d{1,2})x(?P<episode>\d{1,4})"
        r"(?:v\d+)?(?=$|[^a-z0-9])"
    ),
    re.compile(
        r"(?ix)(?:^|[^a-z0-9])(?:episode|ep|e)[ ._-]*(?P<episode>\d{1,4})"
        r"(?:v\d+)?(?=$|[^a-z0-9])"
    ),
    re.compile(
        r"(?ix)(?:^|[ ._])[-–—]+[ ._-]*(?P<episode>\d{1,4})(?:v\d+)?"
        r"(?=$|[ ._()\[\]-])"
    ),
    # Some subtitle providers append their name directly to the episode
    # number, for example: "Show - 01SubsPlease.srt".  A leading separator
    # still makes this an unambiguous episode marker; technical numbers are
    # filtered below.
    re.compile(
        r"(?ix)(?:^|[ ._])[-–—]+[ ._-]*(?P<episode>\d{1,4})(?:v\d+)?"
        r"(?=[a-z])"
    ),
    re.compile(r"(?ix)\[(?P<episode>\d{1,4})(?:v\d+)?\]"),
    re.compile(r"(?ix)\((?P<episode>\d{1,4})(?:v\d+)?\)"),
    # Fansub providers often glue a short tag directly onto the episode
    # number, for example: "yuusya 01ns.srt".  Technical suffixes such as
    # 1080p/10bit are filtered out in extract_episode().
    re.compile(
        r"(?ix)(?:^|[^a-z0-9])(?P<episode>\d{1,4})(?P<suffix>[a-z]+)(?=$|[^a-z0-9])"
    ),
    # The mirror image of the case above: a short name with the episode
    # number glued to the END of the word and no separator at all, for
    # example "peachgirl01.srt" or "Kite13.srt".  Requiring at least three
    # leading letters keeps codec tails such as "x264" out (and the technical
    # number/suffix filters in extract_episode() reject the rest), while the
    # $ anchor means a four-digit run like "Movie2024" never matches.
    re.compile(
        r"(?ix)(?P<prefix>[a-z]{3,})(?P<episode>\d{1,3})(?:v\d+)?$"
    ),
)

TECHNICAL_SUFFIXES = {"p", "i", "bit", "fps", "hz", "ch"}

TECHNICAL_NUMBERS = {
    264,
    265,
    266,
    360,
    480,
    576,
    720,
    1080,
    1440,
    2160,
    4320,
}

LANGUAGE_TAGS = {
    "ar",
    "chi",
    "chs",
    "cht",
    "de",
    "deu",
    "en",
    "eng",
    "es",
    "esp",
    "fr",
    "fre",
    "fra",
    "ja",
    "jpn",
    "ko",
    "kor",
    "kr",
    "pt",
    "ptbr",
    "ru",
    "rus",
    "zh",
    "zho",
    "english",
    "korean",
    "japanese",
    "forced",
    "sdh",
    "signs",
}


@dataclass(frozen=True)
class Episode:
    season: int | None
    number: int

    def __str__(self) -> str:
        if self.season is None:
            return f"E{self.number:02d}"
        return f"S{self.season:02d}E{self.number:02d}"


@dataclass(frozen=True)
class Rename:
    source: Path
    destination: Path
    episode: Episode


def normalize_name(value: str) -> str:
    """Normalize full-width characters and visually equivalent dashes."""
    return unicodedata.normalize("NFKC", value).replace("–", "-").replace("—", "-")


def extract_episode(filename: str) -> Episode | None:
    """Extract an episode identifier without treating codec metadata as one."""
    stem = normalize_name(Path(filename).stem)

    for pattern_number, pattern in enumerate(EPISODE_PATTERNS):
        for match in pattern.finditer(stem):
            season_text = match.groupdict().get("season")
            episode_number = int(match.group("episode"))
            # Bare [1080] and (2024) blocks are commonly technical metadata,
            # not episode markers. Explicit forms such as S01E1080 still win.
            # The attached-provider and bracketed forms can otherwise mistake
            # metadata such as "- 1080p" or "[2024]" for an episode.
            if pattern_number >= 5 and (
                episode_number in TECHNICAL_NUMBERS or 1900 <= episode_number <= 2099
            ):
                continue
            suffix = match.groupdict().get("suffix")
            if pattern_number >= 5 and suffix and suffix.casefold() in TECHNICAL_SUFFIXES:
                continue
            return Episode(int(season_text) if season_text else None, episode_number)

    # Remove leading [release group] blocks before the conservative fallback.
    fallback = re.sub(r"^\s*(?:\[[^]]+\]\s*)+", "", stem)
    candidates: list[tuple[int, int, int]] = []
    for match in re.finditer(r"(?<![a-z0-9])(?P<number>\d{1,4})(?![a-z0-9])", fallback, re.I):
        raw = match.group("number")
        number = int(raw)
        after = fallback[match.end() : match.end() + 5].lower()
        before = fallback[max(0, match.start() - 2) : match.start()].lower()

        if 1900 <= number <= 2099 or number in TECHNICAL_NUMBERS:
            continue
        if re.match(r"(?:p|i|bit|fps|hz|ch)\b", after) or before.endswith("x"):
            continue

        # Zero padding is a useful anime/TV episode signal.  Position is the
        # tie breaker, since an episode number commonly appears near the end.
        score = (2 if len(raw) >= 2 and raw.startswith("0") else 1)
        candidates.append((score, match.start(), number))

    if not candidates:
        return None
    _, _, number = max(candidates)
    return Episode(None, number)


def collect_files(directory: Path, extensions: set[str]) -> list[Path]:
    return sorted(
        (
            item
            for item in directory.iterdir()
            if item.is_file() and item.suffix.casefold() in extensions
        ),
        key=lambda item: item.name.casefold(),
    )


def find_video_for_episode(
    episode: Episode,
    exact_index: dict[Episode, list[Path]],
    number_index: dict[int, list[Path]],
) -> tuple[Path | None, str | None]:
    exact = exact_index.get(episode, [])
    if len(exact) == 1:
        return exact[0], None
    if len(exact) > 1:
        return None, f"multiple videos identify themselves as {episode}"

    # Files in a season-specific directory often omit Sxx.  It is safe to
    # match by episode alone only when that episode number is unique.
    by_number = number_index.get(episode.number, [])
    if len(by_number) == 1:
        return by_number[0], None
    if len(by_number) > 1:
        return None, f"episode {episode.number} occurs in multiple seasons"
    return None, f"no video found for {episode}"


def infer_subtitle_offset(
    unmatched: list[Episode],
    video_episodes: dict[Path, Episode],
) -> int | None:
    """Infer a renumbering offset for subtitles released without season splits.

    Some providers publish a whole show with continuous episode numbers, so a
    season that ships as S02E01..S02E13 videos may have subtitles numbered 14
    to 26.  The offset is accepted only when every unmatched subtitle maps
    onto exactly one distinct video number; ambiguous guesses are rejected so
    the caller can fall back to the explicit --subtitle-offset option.
    """
    if any(episode.season is not None for episode in unmatched):
        return None
    seasons = {episode.season for episode in video_episodes.values()}
    if len(seasons) != 1:
        return None
    subtitle_numbers = sorted({episode.number for episode in unmatched})
    video_numbers = sorted({episode.number for episode in video_episodes.values()})
    if not subtitle_numbers or not video_numbers:
        return None

    video_set = set(video_numbers)
    candidates: list[int] = []
    low = video_numbers[0] - subtitle_numbers[-1]
    high = video_numbers[-1] - subtitle_numbers[0]
    for offset in range(low, high + 1):
        mapped = {number + offset for number in subtitle_numbers}
        if offset != 0 and len(mapped) == len(subtitle_numbers) and mapped <= video_set:
            candidates.append(offset)
    return candidates[0] if len(candidates) == 1 else None


def subtitle_qualifier(subtitle: Path) -> str | None:
    """Return a useful language/accessibility tag for multi-subtitle episodes."""
    # Tags belong at the end of a filename. Searching the whole title would
    # mistake ordinary words such as the French preposition "de" for a tag.
    stem = normalize_name(subtitle.stem).casefold()
    stem = re.sub(r"\s*\([^)]*\)\s*$", "", stem)
    tokens = re.findall(r"[a-z0-9]+", stem)
    found: list[str] = []
    for token in reversed(tokens):
        if token not in LANGUAGE_TAGS:
            break
        if token not in found:
            found.insert(0, token)
    return ".".join(found) if found else None


def build_plan(
    videos: Iterable[Path],
    subtitles: Iterable[Path],
    subtitle_offset: int = 0,
    auto_offset_enabled: bool = True,
) -> tuple[list[Rename], list[tuple[Path, str]], list[Path], int | None]:
    exact_index: dict[Episode, list[Path]] = defaultdict(list)
    number_index: dict[int, list[Path]] = defaultdict(list)
    video_episodes: dict[Path, Episode] = {}
    skipped: list[tuple[Path, str]] = []

    for video in videos:
        episode = extract_episode(video.name)
        if episode is None:
            skipped.append((video, "could not detect a season/episode number"))
            continue
        exact_index[episode].append(video)
        number_index[episode.number].append(video)
        video_episodes[video] = episode

    matches: dict[Path, list[tuple[Path, Episode]]] = defaultdict(list)
    unmatched: list[tuple[Path, Episode, str]] = []
    for subtitle in subtitles:
        episode = extract_episode(subtitle.name)
        if episode is None:
            skipped.append((subtitle, "could not detect a season/episode number"))
            continue
        if subtitle_offset:
            adjusted = episode.number + subtitle_offset
            if adjusted < 1:
                skipped.append((subtitle, f"episode offset produces invalid E{adjusted}"))
                continue
            episode = Episode(episode.season, adjusted)
        video, reason = find_video_for_episode(episode, exact_index, number_index)
        if video is None:
            unmatched.append((subtitle, episode, reason or "no matching video"))
        else:
            matches[video].append((subtitle, episode))

    # Exception handling for providers that publish a whole show with
    # continuous numbering (no per-season split): renumber the unmatched
    # subtitles with an inferred offset when that guess is unambiguous.
    auto_offset: int | None = None
    if unmatched and not subtitle_offset and auto_offset_enabled:
        auto_offset = infer_subtitle_offset(
            [episode for _, episode, _ in unmatched], video_episodes
        )

    if auto_offset is not None:
        seasons = {episode.season for episode in video_episodes.values()}
        video_season = seasons.pop() if len(seasons) == 1 else None
        for subtitle, episode, _reason in unmatched:
            adjusted = Episode(
                episode.season if episode.season is not None else video_season,
                episode.number + auto_offset,
            )
            video, reason = find_video_for_episode(adjusted, exact_index, number_index)
            if video is None:
                skipped.append((subtitle, reason or f"no video found for {adjusted}"))
            else:
                matches[video].append((subtitle, adjusted))
    elif unmatched:
        hint = ""
        if (
            not subtitle_offset
            and auto_offset_enabled
            and all(episode.season is None for _, episode, _ in unmatched)
        ):
            hint = " (subtitles may be numbered continuously; try --subtitle-offset)"
        for subtitle, episode, reason in unmatched:
            skipped.append((subtitle, f"{reason}{hint}"))

    plan: list[Rename] = []
    for video, episode_matches in matches.items():
        by_extension: dict[str, list[tuple[Path, Episode]]] = defaultdict(list)
        for subtitle, episode in episode_matches:
            by_extension[subtitle.suffix.casefold()].append((subtitle, episode))

        for extension, same_type in by_extension.items():
            used_qualifiers: set[str] = set()
            for position, (subtitle, episode) in enumerate(same_type, start=1):
                qualifier = ""
                already_exact = subtitle.stem == video.stem
                if len(same_type) > 1 and not already_exact:
                    detected = subtitle_qualifier(subtitle)
                    if detected and detected not in used_qualifiers:
                        qualifier = f".{detected}"
                        used_qualifiers.add(detected)
                    else:
                        qualifier = f".track{position}"
                # Rename in place even when video and subtitle directories differ.
                destination = subtitle.with_name(f"{video.stem}{qualifier}{extension}")
                plan.append(Rename(subtitle, destination, episode))

    # A target that already exists is never overwritten.  Duplicate targets
    # are also rejected before any filesystem changes are made.
    destination_counts: dict[Path, int] = defaultdict(int)
    for item in plan:
        destination_counts[item.destination] += 1

    safe_plan: list[Rename] = []
    for item in plan:
        same_file = item.source == item.destination
        if destination_counts[item.destination] > 1:
            skipped.append((item.source, f"duplicate destination: {item.destination.name}"))
        elif item.destination.exists() and not same_file:
            skipped.append((item.source, f"destination already exists: {item.destination.name}"))
        elif not same_file:
            safe_plan.append(item)

    matched_videos = set(matches)
    missing_subtitles = sorted(
        (video for video in video_episodes if video not in matched_videos),
        key=lambda item: item.name.casefold(),
    )
    return (
        sorted(safe_plan, key=lambda item: item.source.name.casefold()),
        skipped,
        missing_subtitles,
        auto_offset,
    )


def print_report(
    videos: list[Path],
    subtitles: list[Path],
    plan: list[Rename],
    skipped: list[tuple[Path, str]],
    missing_subtitles: list[Path],
    auto_offset: int | None = None,
) -> None:
    print(f"Found {len(videos)} video(s), {len(subtitles)} subtitle(s).")
    if auto_offset is not None:
        print(
            f"\nApplied automatic subtitle offset {auto_offset:+d}: the subtitles are "
            "numbered continuously without a season split."
        )
    if plan:
        print("\nRename preview:")
        for item in plan:
            print(f"  [{item.episode}] {item.source.name}")
            print(f"       -> {item.destination.name}")
    else:
        print("\nNo files need renaming.")

    if skipped:
        print("\nSkipped:")
        for path, reason in sorted(skipped, key=lambda item: item[0].name.casefold()):
            print(f"  {path.name}: {reason}")

    if missing_subtitles:
        print("\nVideos with no matching subtitle:")
        for video in missing_subtitles:
            episode = extract_episode(video.name)
            label = f"[{episode}] " if episode else ""
            print(f"  {label}{video.name}")


def normalize_extensions(values: list[str] | None) -> set[str]:
    if not values:
        return set(SUBTITLE_EXTENSIONS)
    result: set[str] = set()
    for value in values:
        for extension in value.split(","):
            extension = extension.strip().casefold()
            if extension:
                result.add(extension if extension.startswith(".") else f".{extension}")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rename subtitles to their matching video names using episode numbers."
    )
    parser.add_argument(
        "--video-dir",
        type=Path,
        default=Path.cwd(),
        help="video directory (default: current directory)",
    )
    parser.add_argument(
        "--subtitle-dir",
        type=Path,
        help="subtitle directory (default: video directory)",
    )
    parser.add_argument(
        "-e",
        "--ext",
        action="append",
        help="subtitle extension; repeat or comma-separate (default: all known formats)",
    )
    parser.add_argument(
        "--subtitle-offset",
        type=int,
        default=0,
        help="add this number to subtitle episode numbers (default: 0)",
    )
    parser.add_argument(
        "--no-auto-offset",
        action="store_true",
        help="disable automatic renumbering of continuously numbered subtitles",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("-n", "--dry-run", action="store_true", help="preview only")
    mode.add_argument("-y", "--yes", action="store_true", help="rename without prompting")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    video_dir = args.video_dir.expanduser().resolve()
    subtitle_dir = (args.subtitle_dir or args.video_dir).expanduser().resolve()

    for label, directory in (("video", video_dir), ("subtitle", subtitle_dir)):
        if not directory.is_dir():
            print(f"Error: {label} directory does not exist: {directory}", file=sys.stderr)
            return 2

    subtitle_extensions = normalize_extensions(args.ext)
    videos = collect_files(video_dir, VIDEO_EXTENSIONS)
    subtitles = collect_files(subtitle_dir, subtitle_extensions)
    plan, skipped, missing_subtitles, auto_offset = build_plan(
        videos, subtitles, args.subtitle_offset, not args.no_auto_offset
    )
    print_report(videos, subtitles, plan, skipped, missing_subtitles, auto_offset)

    if not plan:
        return 0
    if args.dry_run:
        print("\nDry run: no files were changed.")
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            print("\nNo files changed (use --yes to apply in non-interactive mode).")
            return 0
        answer = input(f"\nRename {len(plan)} file(s)? [y/N] ").strip().casefold()
        if answer not in {"y", "yes"}:
            print("Cancelled; no files were changed.")
            return 0

    renamed = 0
    for item in plan:
        try:
            # os.rename is atomic on the same filesystem; the existence check
            # prevents accidental overwrite if a file appeared after preview.
            if item.destination.exists():
                print(f"SKIP {item.source.name}: destination appeared during run")
                continue
            os.rename(item.source, item.destination)
            renamed += 1
            print(f"RENAMED {item.source.name} -> {item.destination.name}")
        except OSError as error:
            print(f"ERROR {item.source.name}: {error}", file=sys.stderr)

    print(f"\nRenamed {renamed}/{len(plan)} file(s).")
    return 0 if renamed == len(plan) else 1


if __name__ == "__main__":
    raise SystemExit(main())
