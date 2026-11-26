"""Pattern plugins: (stable ID, pure detector(context) -> evidence list).

Add new detector modules here. Sensors own mechanics; detectors own recognition;
policy.py owns scoring; parameters.json owns values. Do not edit older versions.
"""
from dataclasses import dataclass
from . import special_preparation

@dataclass(frozen=True)
class Pattern:
    id: str
    detector: object
    value_mode: str


PATTERNS=(Pattern('rocket_preparation',special_preparation.rockets,'reach'),
          Pattern('bomb_preparation',special_preparation.bombs,'reach'),
          Pattern('propeller_preparation',special_preparation.propellers,'availability'),
          Pattern('color_preparation',special_preparation.color_balls,'availability'))


def detect(context):
    return {pattern.id:pattern.detector(context) for pattern in PATTERNS}
