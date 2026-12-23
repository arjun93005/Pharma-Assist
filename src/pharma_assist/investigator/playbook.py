"""The playbook: everything about the investigator that it is allowed to improve.

The improver never edits code. It proposes a change to one of these fields, and the limits below
apply to whatever it proposes. Each version is a file, so every change can be read and undone.
"""

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Playbook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # When FDA report counts are a signal. The defaults are the widely used Evans criteria.
    min_reports: int = Field(3, ge=1, le=100, description="Fewest reports that count as a signal")
    min_prr: float = Field(2.0, ge=1.1, le=10, description="Lowest PRR that counts as a signal")
    min_chi_squared: float = Field(4.0, ge=1, le=100, description="Lowest chi-squared for a signal")

    # How much each kind of evidence counts, and the total needed to call it a signal.
    reports_weight: float = Field(1.5, ge=0, le=5, description="Points for an FDA report signal")
    study_weight: float = Field(1.0, ge=0, le=5, description="Points for one strong study")
    max_study_points: float = Field(2.0, ge=0, le=5, description="Cap on points from all studies")
    signal_threshold: float = Field(2.0, ge=0.5, le=8, description="Points needed for a signal")

    max_studies: int = Field(6, ge=2, le=10, description="Studies read per search")
    max_rounds: int = Field(2, ge=1, le=3, description="Evidence rounds, the first included")

    planner_guidance: str = Field(
        "", max_length=600, description="Extra advice on choosing reaction terms and searches"
    )
    study_guidance: str = Field(
        "", max_length=600, description="Extra advice on judging what a study shows"
    )
    critic_guidance: str = Field(
        "", max_length=600, description="Extra advice on spotting gaps and other explanations"
    )


class PlaybookVersion(BaseModel):
    version: int
    playbook: Playbook
    parent: int | None = None
    change: str = "First version"
    reason: str = ""
    scores: dict[str, dict[str, float]] = Field(default_factory=dict)


class PlaybookStore:
    """Versions are saved as v001.json, v002.json and so on. ACTIVE names the one in use."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def _path(self, version: int) -> Path:
        return self._folder / f"v{version:03}.json"

    def versions(self) -> list[PlaybookVersion]:
        paths = sorted(self._folder.glob("v*.json"))
        return [PlaybookVersion.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]

    @property
    def active_version(self) -> int:
        path = self._folder / "ACTIVE"
        return int(path.read_text(encoding="utf-8")) if path.exists() else 1

    def active(self) -> Playbook:
        path = self._path(self.active_version)
        if not path.exists():
            return Playbook()
        return PlaybookVersion.model_validate_json(path.read_text(encoding="utf-8")).playbook

    def propose(self, playbook: Playbook, **details: object) -> PlaybookVersion:
        """Save a new version without using it. A person activates it."""
        self._folder.mkdir(parents=True, exist_ok=True)
        numbers = [int(re.sub(r"\D", "", p.stem)) for p in self._folder.glob("v*.json")]
        entry = PlaybookVersion(
            version=max(numbers, default=0) + 1,
            playbook=playbook,
            parent=self.active_version if numbers else None,
            **details,  # type: ignore[arg-type]
        )
        text = entry.model_dump_json(indent=2)
        self._path(entry.version).write_text(text + "\n", encoding="utf-8")
        return entry

    def activate(self, version: int) -> None:
        if not self._path(version).exists():
            raise ValueError(f"There is no playbook version {version}.")
        (self._folder / "ACTIVE").write_text(f"{version}\n", encoding="utf-8")
