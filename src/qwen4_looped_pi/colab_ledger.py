"""One locked reservation at a time against the project's Colab CU ledger."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


class BudgetStop(RuntimeError):
    """Stop dispatch and shut down the allocation immediately."""


def amount(value):
    try:
        n = Decimal(str(value))
    except ArithmeticError as exc:
        raise BudgetStop(f"Invalid numerical measurement: {value!r}") from exc
    if not n.is_finite() or n < 0:
        raise BudgetStop(f"Invalid CU or time measurement: {value!r}")
    return n


@dataclass(frozen=True)
class Usage:
    balance: Decimal
    rate: Decimal
    assignments: int


def query_colab_usage():
    try:
        output = subprocess.check_output(["colab", "usage"], text=True, timeout=30)
        balance = re.search(r"^Current balance: ([\d.]+) compute units$", output, re.M)[1]
        rate = re.search(r"^Usage rate: ([\d.]+)/hr$", output, re.M)[1]
        count = re.search(r"^Active assignments: (\d+)$", output, re.M)[1]
        return Usage(amount(balance), amount(rate), int(count))
    except (OSError, subprocess.SubprocessError, ArithmeticError, TypeError) as exc:
        raise BudgetStop("Unable to verify live balance with colab usage") from exc


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        try:
            json.dump(value, out, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


class ColabLedger:
    def __init__(self, path="configs/budget_ledger.json", *, telemetry=None, usage=query_colab_usage):
        self.path = Path(path)
        self.telemetry = Path(telemetry) if telemetry else self.path.with_suffix(".jsonl")
        self.usage = usage

    @contextmanager
    def _locked(self):
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(self.path.read_text())
            if amount(data["starting_balance_cu"]) != Decimal("833.05"):
                raise BudgetStop("Unexpected starting balance")
            yield data

    def _event(self, event, **fields):
        item = dict(at=datetime.now(timezone.utc).isoformat(), event=event, **fields)
        self.telemetry.parent.mkdir(parents=True, exist_ok=True)
        with self.telemetry.open("a") as out:
            out.write(json.dumps(item, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
        return item

    def _guard(self, data, phase, usage, rate, hours, lag, in_progress=Decimal(0)):
        if phase not in data["phases"] or phase == "protected_reserve":
            raise BudgetStop(f"Phase unavailable for launches: {phase}")
        rate = max(amount(rate), amount(usage.rate))
        if not rate or not amount(hours) or not amount(lag):
            raise BudgetStop("Positive upper rate, batch hours and shutdown lag are required")
        reserve = rate * (amount(hours) + amount(lag))
        phase_data = data["phases"][phase]
        balance = amount(usage.balance)
        floor = max(Decimal("133.05"), amount(data["hard_balance_floor_cu"]))
        cap = min(Decimal(700), amount(data["authorized_spend_cap_cu"]))
        tracked = sum(amount(p["spent_cu"]) for p in data["phases"].values()) + in_progress
        spent = max(tracked, Decimal("833.05") - balance)
        if balance - reserve < floor or spent + reserve > cap:
            raise BudgetStop(f"Global cap/floor breached by forecast of {reserve} CU at balance {balance}")
        if amount(phase_data["spent_cu"]) + in_progress + reserve > amount(phase_data["cap_cu"]):
            raise BudgetStop(f"{phase} cap exceeded by forecast of {reserve} CU")
        return float(reserve)

    def begin_session(self, phase, *, upper_rate, next_batch_hours, shutdown_lag_hours, policy=""):
        with self._locked() as data:
            try:
                if data.get("active_session"):
                    raise BudgetStop("Another reservation is open")
                usage = self.usage()
                if usage.assignments:
                    raise BudgetStop("An account allocation is already active")
                forecast = self._guard(data, phase, usage, upper_rate, next_batch_hours, shutdown_lag_hours)
            except BudgetStop as exc:
                self._event("refused", phase=phase, reason=str(exc))
                raise
            session = uuid.uuid4().hex
            entry = self._event(
                "reserved",
                session=session,
                phase=phase,
                policy=policy,
                pre_balance_cu=float(usage.balance),
                upper_rate=float(upper_rate),
                forecast_cu=forecast,
                shutdown_lag_hours=float(shutdown_lag_hours),
            )
            data["active_session"] = dict(
                entry,
                last_balance_cu=float(usage.balance),
                accrued_cu=0,
                started_epoch=time.time(),
                rate_epoch=time.time(),
                rate_balance_cu=float(usage.balance),
            )
            data["entries"].append(entry)
            atomic_json(self.path, data)
            return session

    @staticmethod
    def _active(data, session):
        active = data.get("active_session")
        if not active or active["session"] != session:
            raise BudgetStop("Unknown reservation")
        return active

    @staticmethod
    def _accrue(active, balance):
        delta = max(Decimal(0), amount(active["last_balance_cu"]) - amount(balance))
        active["last_balance_cu"] = float(balance)
        accrued = amount(active["accrued_cu"]) + delta
        active["accrued_cu"] = float(accrued)
        return accrued

    def check_batch(self, session, *, next_batch_hours, shutdown_lag_hours=None, upper_rate=None, work=""):
        with self._locked() as data:
            active = self._active(data, session)
            try:
                usage = self.usage()
                if usage.assignments > 1:
                    raise BudgetStop("Multiple account allocations detected")
                accrued = self._accrue(active, usage.balance)
                now = time.time()
                elapsed = now - active.get("rate_epoch", now)
                measured = Decimal(0)
                if elapsed >= 60:
                    measured = (
                        max(Decimal(0), amount(active["rate_balance_cu"]) - amount(usage.balance))
                        * 3600
                        / amount(elapsed)
                    )
                    active.update(rate_epoch=now, rate_balance_cu=float(usage.balance))
                active["upper_rate"] = float(
                    max(amount(active["upper_rate"]), amount(upper_rate or 0), amount(usage.rate), measured)
                )
                lag = max(amount(active["shutdown_lag_hours"]), amount(shutdown_lag_hours or 0))
                active["shutdown_lag_hours"] = float(lag)
                if active.get("stopped"):
                    raise BudgetStop("Reservation is stopped and must be reconciled")
                forecast = self._guard(
                    data, active["phase"], usage, active["upper_rate"], next_batch_hours, lag, accrued
                )
            except BudgetStop as exc:
                active["stopped"] = True
                self._event("kill", session=session, reason=str(exc))
                atomic_json(self.path, data)
                raise
            self._event(
                "heartbeat",
                session=session,
                work=work,
                balance_cu=float(usage.balance),
                observed_rate=float(usage.rate),
                upper_rate=active["upper_rate"],
                elapsed_seconds=now - active.get("started_epoch", now),
                policy=active["policy"],
                accrued_cu=float(accrued),
                forecast_cu=forecast,
            )
            atomic_json(self.path, data)
            return forecast

    def end_session(self, session):
        with self._locked() as data:
            active = self._active(data, session)
            usage = self.usage()
            if usage.assignments:
                raise BudgetStop("Release the allocation before reconciling its final balance")
            spent = self._accrue(active, usage.balance)
            phase = data["phases"][active["phase"]]
            phase["spent_cu"] = float(amount(phase["spent_cu"]) + spent)
            entry = self._event(
                "reconciled",
                session=session,
                phase=active["phase"],
                pre_balance_cu=active["pre_balance_cu"],
                post_balance_cu=float(usage.balance),
                spent_cu=float(spent),
            )
            data["entries"].append(entry)
            del data["active_session"]
            atomic_json(self.path, data)
            total = sum(amount(p["spent_cu"]) for p in data["phases"].values())
            if (
                amount(usage.balance) < max(Decimal("133.05"), amount(data["hard_balance_floor_cu"]))
                or total > min(Decimal(700), amount(data["authorized_spend_cap_cu"]))
                or amount(phase["spent_cu"]) > amount(phase["cap_cu"])
            ):
                raise BudgetStop("Final balance reconciled with an actual budget overrun")
            return entry

    def run_guarded(
        self,
        phase,
        *,
        work_command,
        shutdown_command,
        upper_rate,
        next_batch_hours,
        shutdown_lag_hours,
        policy="",
    ):
        """Guard a foreground launch-and-work command. Run the supplied Colab release command on every exit."""
        if not work_command or not shutdown_command:
            raise ValueError("Provide both foreground work and a session-specific release command")
        session = self.begin_session(
            phase,
            upper_rate=upper_rate,
            next_batch_hours=next_batch_hours,
            shutdown_lag_hours=shutdown_lag_hours,
            policy=policy,
        )
        proc = None
        try:
            proc = subprocess.Popen(
                work_command, start_new_session=True, env={**os.environ, "COLAB_BUDGET_RESERVATION": session}
            )
            until = time.monotonic() + 3600 * float(next_batch_hours)
            while proc.poll() is None:
                seconds = until - time.monotonic()
                if seconds <= 0:
                    raise BudgetStop("Reserved wall-clock budget expired")
                try:
                    proc.wait(timeout=min(60, seconds))
                except subprocess.TimeoutExpired:
                    self.check_batch(
                        session,
                        next_batch_hours=max(0.000001, (until - time.monotonic()) / 3600),
                        work="foreground work",
                    )
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, work_command)
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            # Even a failed launcher can leave a billed allocation behind.
            until = time.monotonic() + 3600 * float(shutdown_lag_hours)
            subprocess.run(shutdown_command, check=True, timeout=max(1, until - time.monotonic()))
            while self.usage().assignments:
                if time.monotonic() >= until:
                    raise BudgetStop("Allocation still active after the reserved shutdown lag")
                time.sleep(min(2, max(0, until - time.monotonic())))
            self.end_session(session)
        return session


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", default="configs/budget_ledger.json")
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("begin", "check", "run"):
        cmd = commands.add_parser(name)
        cmd.add_argument("key", help="Phase for begin, reservation ID for check")
        if name == "run":
            cmd.add_argument(
                "--work-command",
                type=json.loads,
                required=True,
                help="Foreground launch-and-work argv as JSON",
            )
            cmd.add_argument(
                "--shutdown-command",
                type=json.loads,
                required=True,
                help="Session-specific release argv as JSON",
            )
        cmd.add_argument("--upper-rate", required=True, type=Decimal)
        cmd.add_argument("--next-batch-hours", required=True, type=Decimal)
        cmd.add_argument("--shutdown-lag-hours", required=True, type=Decimal)
    commands.add_parser("end").add_argument("key")
    args = vars(parser.parse_args())
    ledger = ColabLedger(args.pop("ledger"))
    method = {
        "begin": ledger.begin_session,
        "check": ledger.check_batch,
        "end": ledger.end_session,
        "run": ledger.run_guarded,
    }[args.pop("operation")]
    print(json.dumps(method(args.pop("key"), **args)))
