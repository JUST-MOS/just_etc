"""Read calibrated conditions as JSON Lines and print JUST exposure advice.

One process follows one single-shutter exposure. Events can come from a file
or from standard input. The program never issues telescope or shutter commands.
See doc/realtime_observing_zh.md for the reference and timestamp conventions.
"""
import argparse
import contextlib
import json
import math
import sys

from just_etc import JUSTExposureTimeCalculator, load_template, normalize_to_mag
from just_etc.realtime import ExposureAdvisor
from just_etc.realtime_adapter import build_reference
from just_etc.realtime_depth import ReferenceDepth


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError("{} must be a finite JSON number".format(name))
    return float(value)


def follow_events(stream, advisor, ref, guide_age, sky_age, *, depth, max_reference_s):
    """Sample times are arrival times; calibration ages use acquisition times."""
    last_time = None
    opened = closed = False
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            kind, now = row["event"], _number(row["time_s"], "time_s")
            if closed or (last_time is not None and now < last_time):
                raise ValueError("Events must arrive before close and in time order")
            if kind == "sample":
                valid = row.get("valid", True)
                if not isinstance(valid, bool):
                    raise ValueError("valid must be a boolean")
                if valid:
                    measured = [
                        _number(row[key], key) for key in ("guide_measured_s", "sky_measured_s")
                    ]
                    if any(t > now for t in measured):
                        raise ValueError("A measurement is dated after its arrival")
                    expires = min(measured[0] + guide_age, measured[1] + sky_age)
                    sample = ref.sample(
                        now,
                        source_factor=row["source_factor"],
                        sky_factor=row["sky_factor"],
                        valid=expires >= now,
                        valid_until_s=expires,
                    )
                else:
                    sample = ref.sample(now, valid=False)
                advisor.update(sample)
            elif kind == "open" and not opened:
                advisor.start(now)
                opened = True
            elif kind == "close" and opened:
                closed = True
            elif kind != "tick":
                raise ValueError("Unexpected event {!r} for this shutter state".format(kind))
            decision = advisor.advise(now)
            last_time = now
            equivalent = depth.invert(decision.snr, max_reference_s=max_reference_s)
            yield dict(
                event=kind,
                time_s=now,
                status="closed" if closed else decision.status,
                elapsed_s=decision.elapsed_s,
                estimated_snr=decision.snr,
                estimated_reference_s=equivalent.seconds,
                reference_status=equivalent.status,
                target_snr=advisor.target_snr,
                remaining_s=None if closed else decision.remaining_s,
                predicted_total_s=None if closed else decision.total_s,
                reason=("external shutter-close event; final model assessment: " if closed else "")
                + decision.reason,
            )
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError("event line {}: {}".format(line_number, error)) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", nargs="?", type=argparse.FileType("r"), default=sys.stdin)
    parser.add_argument(
        "--r-mag",
        type=float,
        default=18.5,
        help="approximate ETC total r AB magnitude before foreground extinction, using a 6231 ± 600 Å window",
    )
    parser.add_argument(
        "--redshift",
        type=float,
        default=0.2,
        help="shift rest-frame template before r normalization",
    )
    parser.add_argument("--template", default="galaxy/elliptical_001.fits")
    parser.add_argument(
        "--reff",
        type=float,
        default=0.8,
        help="ETC effective radius in arcsec, zero for point source",
    )
    goals = parser.add_mutually_exclusive_group()
    goals.add_argument(
        "--snr", type=float, help="target S/N (default 5, if no reference duration given)"
    )
    goals.add_argument(
        "--reference-seconds", type=float, help="match the reference S/N at this many seconds"
    )
    parser.add_argument(
        "--max-reference",
        type=float,
        default=14400.0,
        help="upper bound in seconds for reporting equivalent reference time",
    )
    parser.add_argument(
        "--reference-conditions",
        type=argparse.FileType("r"),
        help="JSON overrides of the reference ETC conditions, excluding r_eff (use --reff)",
    )
    parser.add_argument(
        "--unit", choices=("per_pixel", "per_sqrt_angstrom"), default="per_sqrt_angstrom"
    )
    parser.add_argument("--arm", type=int, default=1, help="zero-based spectrograph arm index")
    parser.add_argument(
        "--window", nargs=2, type=float, metavar=("LOW_A", "HIGH_A"), default=(6000.0, 6500.0)
    )
    parser.add_argument(
        "--max-shutter", type=float, default=3600.0, help="upper limit in open-shutter seconds"
    )
    parser.add_argument("--step", type=float, default=2.0, help="forecast decision grid in seconds")
    parser.add_argument(
        "--guide-age", type=float, default=60.0, help="maximum age of a guide measurement (s)"
    )
    parser.add_argument(
        "--sky-age", type=float, default=90.0, help="maximum age of a sky measurement (s)"
    )
    args = parser.parse_args()
    if not all(
        math.isfinite(v) and v >= 0 for v in (args.redshift, args.reff)
    ) or not math.isfinite(args.r_mag):
        parser.error("Invalid template redshift, angular radius or magnitude")
    if not all(math.isfinite(v) and v > 0 for v in (args.guide_age, args.sky_age)):
        parser.error("Measurement age limits must be positive and finite")
    if not math.isfinite(args.max_reference) or args.max_reference <= 0:
        parser.error("--max-reference must be positive and finite")
    if args.reference_seconds is not None and (
        not math.isfinite(args.reference_seconds)
        or not 0 < args.reference_seconds <= args.max_reference
    ):
        parser.error("--reference-seconds must be finite, positive and within --max-reference")
    conditions = {}
    if args.reference_conditions is not None:
        try:
            conditions = json.load(args.reference_conditions)
        except ValueError as error:
            parser.error(str(error))
        if not isinstance(conditions, dict) or "r_eff" in conditions:
            parser.error("Expected an ETC conditions object without r_eff (use --reff)")
    with contextlib.redirect_stdout(sys.stderr):
        wave, flux = load_template(args.template)
        wave = wave * (1 + args.redshift)
        # The input magnitude sets the flux scale before the ETC foreground attenuation.
        flux, _ = normalize_to_mag(wave, flux, args.r_mag, band="r")
        calc = JUSTExposureTimeCalculator(calc_mode="fast")
        calc.set_obs_conditions(r_eff=args.reff, **conditions)
        ref = build_reference(calc, wave, flux, arm=args.arm, window_A=tuple(args.window))
    depth = ReferenceDepth(ref, snr_unit=args.unit)
    goal = (
        depth.snr_at(args.reference_seconds)
        if args.reference_seconds is not None
        else (5.0 if args.snr is None else args.snr)
    )
    advisory = ExposureAdvisor(
        ref.wavelength_A,
        ref.pixel_width_A,
        arm=ref.arm,
        window_A=ref.window_A,
        target_snr=goal,
        snr_unit=args.unit,
        max_exposure_s=args.max_shutter,
        max_age_s=max(args.guide_age, args.sky_age),
        decision_step_s=args.step,
        valid_mask=ref.valid_mask,
    )
    try:
        for out in follow_events(
            args.events,
            advisory,
            ref,
            args.guide_age,
            args.sky_age,
            depth=depth,
            max_reference_s=args.max_reference,
        ):
            print(json.dumps(out, allow_nan=False), flush=True)
    except ValueError as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
