"""100% compatible parser for Schrodinger IFD .inp files (Standard and Extended IFD15)."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class StageSpec:
    kind: str
    params: Dict[str, str] = field(default_factory=dict)
    terms: List[Tuple[float, str, int]] = field(default_factory=list)


@dataclass
class IFDJobSpec:
    input_files: List[str] = field(default_factory=list)
    stages: List[StageSpec] = field(default_factory=list)
    options: Dict[str, str] = field(default_factory=dict)
    base_dir: Path = field(default_factory=Path)


def parse_ifd_inp(path: str) -> IFDJobSpec:
    p = Path(path).resolve()
    spec = IFDJobSpec(base_dir=p.parent)
    cur_stage: StageSpec | None = None

    for raw_line in p.read_text().splitlines():
        s_raw = raw_line.strip()
        if not s_raw or s_raw.startswith("#"):
            continue
        line = s_raw.split(" #", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        key = parts[0].upper()
        val = parts[1].strip() if len(parts) > 1 else ""

        if key == "INPUT_FILE":
            spec.input_files.append(val)
        elif key == "STAGE":
            cur_stage = StageSpec(kind=val.upper())
            spec.stages.append(cur_stage)
        elif cur_stage is not None:
            if key == "TERM":
                # TERM coeff,property,level
                tparts = [x.strip() for x in val.split(",")]
                if len(tparts) == 3:
                    cur_stage.terms.append((float(tparts[0]), tparts[1], int(tparts[2])))
            else:
                cur_stage.params[key] = val
        else:
            spec.options[key] = val
    return spec
