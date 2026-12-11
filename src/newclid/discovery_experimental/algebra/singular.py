"""Persistent Singular subprocess protocol for exact guard search."""

import atexit
import os
import re
import select
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from flint import fmpz, fmpz_mpoly
from sympy import Expr
from sympy.printing.str import StrPrinter

_MAX_SESSION_QUERIES = 1000

_PROGRAM = r"""
proc ndg_query() {
int ndg_t0=rtimer;
ring ndg_r=0,(@VARS@),dp;
short=0;
ideal ndg_I=@INPUTS@;
ideal ndg_G=@INITIAL_BASIS@;
attrib(ndg_G,"isSB",1);
ideal ndg_ib=ndg_G;
ideal ndg_F=@FACTORS@;
intvec ndg_sat_ok=@SAT_OK@;
poly ndg_h=@GOAL@;
intvec ndg_used; intvec ndg_powers;
int ndg_nused=0; int ndg_inconsistent=0; int ndg_sat_timeout=0; int ndg_i; int ndg_j; int ndg_k; int ndg_calls=0; int ndg_feasible; int ndg_changed; int ndg_qi;
ideal ndg_H; ideal ndg_q; poly ndg_f;
if(reduce(1,ndg_G)==0) {ndg_inconsistent=1;}
for(ndg_i=1;ndg_i<=@NREQ@;ndg_i++) {
 ndg_f=reduce(ndg_F[ndg_i],ndg_G);
 if(ndg_f==0) {ndg_inconsistent=1;break;}
}
// A direct localization identity already proves the implication. Keep the
// original basis and record its nonzero multiplier for the FLINT verifier.
poly ndg_hrem=reduce(ndg_h,ndg_G);
poly ndg_h2rem;
if(ndg_hrem!=0) {
 if(size(ndg_h)<size(ndg_hrem)) {ndg_h2rem=reduce(ndg_h^2,ndg_G);}
 else {ndg_h2rem=reduce(ndg_hrem^2,ndg_G);}
}
poly ndg_once; poly ndg_twice; poly ndg_f2rem;
ideal ndg_rf;
int ndg_direct_exp=0;
if(ndg_inconsistent==0 && ndg_hrem!=0 && ndg_h2rem!=0) {
 for(ndg_i=1;ndg_i<=@NFACT@;ndg_i++) {
  ndg_f=reduce(ndg_F[ndg_i],ndg_G);
  ndg_rf[ndg_i]=ndg_f;
  if(ndg_f!=0 && deg(ndg_f)>0) {
   ndg_once=reduce(ndg_hrem*ndg_f,ndg_G);
   if(ndg_once==0) {ndg_direct_exp=1;ndg_k=1;}
   else {
    ndg_twice=reduce(ndg_once*ndg_f,ndg_G);
    if(ndg_twice==0) {ndg_direct_exp=1;ndg_k=2;}
    else {
     ndg_once=reduce(ndg_h2rem*ndg_f,ndg_G);
     if(ndg_once==0) {ndg_direct_exp=2;ndg_k=1;}
     else {if(reduce(ndg_once*ndg_f,ndg_G)==0) {ndg_direct_exp=2;ndg_k=2;}}
    }
   }
   if(ndg_direct_exp!=0) {
    ndg_nused++;ndg_used[ndg_nused]=ndg_i;ndg_powers[ndg_nused]=ndg_k;
    break;
   }
  }
 }
}
if(ndg_inconsistent==0 && ndg_direct_exp==0 && ndg_hrem!=0 && ndg_h2rem!=0) {
 int ndg_basis_changed=0;
 for(ndg_i=1;ndg_i<=@NFACT@;ndg_i++) {
  if(ndg_sat_ok[ndg_i]==1) {
   if(ndg_basis_changed) {ndg_f=reduce(ndg_F[ndg_i],ndg_G);}
   else {ndg_f=ndg_rf[ndg_i];}
   if(ndg_f!=0 && deg(ndg_f)>0) {
    ndg_f2rem=reduce(ndg_f^2,ndg_G);
    if(ndg_f2rem==0 || deg(ndg_f2rem)>0) {
     if(rtimer-ndg_t0>=@MAXMS@) {ndg_sat_timeout=1;break;}
     if(ndg_i>@NREQ@) {
      ndg_calls++;
      if(ndg_calls>@MAXSAT@) {break;}
     }
     ndg_H=ndg_G; ndg_k=0;
     while(1) {
      if(rtimer-ndg_t0>=@MAXMS@) {ndg_sat_timeout=1;break;}
      ndg_q=quotient(ndg_H,ideal(ndg_f));
      ndg_changed=0;
      for(ndg_qi=1;ndg_qi<=ncols(ndg_q);ndg_qi++) {if(reduce(ndg_q[ndg_qi],ndg_H,5)!=0) {ndg_changed=1;break;}}
      if(!ndg_changed) {break;}
      ndg_H=std(ndg_q); ndg_k++;
     }
     if(ndg_sat_timeout) {break;}
     ndg_feasible=1;
     if(reduce(1,ndg_H)==0 || size(reduce(ndg_H,ndg_G))==0) {ndg_feasible=0;}
     for(ndg_j=1;ndg_j<=@NREQ@;ndg_j++) {if(reduce(ndg_F[ndg_j],ndg_H)==0) {ndg_feasible=0;}}
     if(ndg_feasible) {
      ndg_G=ndg_H;ndg_nused++;ndg_used[ndg_nused]=ndg_i;ndg_powers[ndg_nused]=ndg_k;
      ndg_basis_changed=1;
      ndg_hrem=reduce(ndg_h,ndg_G);
      if(ndg_hrem==0) {break;}
      ndg_h2rem=reduce(ndg_h^2,ndg_G);
      if(ndg_h2rem==0) {break;}
     }
    }
   }
  }
 }
}
if(ndg_inconsistent) {print("NDG_STATUS:inconsistent");}
else {
 if(ndg_sat_timeout) {print("NDG_STATUS:sat_timeout");}
 else {
  if(ndg_direct_exp==0 && ndg_hrem!=0 && ndg_h2rem!=0) {print("NDG_STATUS:unproved");}
  else {
   int ndg_exp=1;
   if(ndg_direct_exp!=0) {ndg_exp=ndg_direct_exp;}
   else {if(ndg_hrem!=0) {ndg_exp=2;}}
   print("NDG_STATUS:certified");
   print("NDG_USED:"+string(ndg_used));print("NDG_POWERS:"+string(ndg_powers));
   print("NDG_EXPONENT:"+string(ndg_exp));
   if(@EMIT_BASIS@) {
    print("NDG_GB_SIZE:"+string(ncols(ndg_ib)));
    for(ndg_i=1;ndg_i<=ncols(ndg_ib);ndg_i++) {print("NDG_GB_"+string(ndg_i)+":"+string(ndg_ib[ndg_i]));}
   }
  }
 }
}
}
ndg_query();
kill ndg_query;
print("@DONE_MARKER@");
"""


@dataclass
class _SingularSession:
    pid: int
    binary: str
    proc: subprocess.Popen[bytes]
    buffer: bytearray = field(default_factory=bytearray)
    queries: int = 0
    seq: int = 0

    def query(self, text: str, marker: str, timeout: float) -> tuple[bool, str]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        in_fd = self.proc.stdin.fileno()
        out_fd = self.proc.stdout.fileno()
        payload = text.encode("utf-8")
        view = memoryview(payload)
        written = 0
        deadline = time.monotonic() + timeout
        marker_bytes = marker.encode("utf-8")
        lines: list[str] = []
        while True:
            while (newline := self.buffer.find(b"\n")) != -1:
                raw_line = bytes(self.buffer[:newline]).rstrip(b"\r")
                del self.buffer[: newline + 1]
                if raw_line == marker_bytes:
                    return True, "\n".join(lines)
                lines.append(raw_line.decode("utf-8", errors="replace"))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, "\n".join(lines)
            write_fds = [in_fd] if written < len(payload) else []
            readable, writable, _ = select.select([out_fd], write_fds, [], remaining)
            if not readable and not writable:
                return False, "\n".join(lines)
            if writable:
                try:
                    written += os.write(in_fd, view[written : written + 65536])
                except BlockingIOError:
                    pass
            if readable:
                try:
                    chunk = os.read(out_fd, 65536)
                except BlockingIOError:
                    chunk = None
                if chunk is not None:
                    if not chunk:
                        tail = (
                            bytes(self.buffer).decode("utf-8", errors="replace").strip()
                        )
                        if tail:
                            lines.append(tail)
                        raise EOFError("\n".join(lines))
                    self.buffer.extend(chunk)


_SESSION: _SingularSession | None = None


def _close_session(*, force: bool = False) -> None:
    global _SESSION
    session = _SESSION
    _SESSION = None
    if session is None:
        return
    if session.pid != os.getpid():
        # Inherited across fork: detach parent pipe FDs without touching parent's child.
        for stream in (session.proc.stdin, session.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        return
    proc = session.proc
    if not force and proc.poll() is None and proc.stdin is not None:
        try:
            os.write(proc.stdin.fileno(), b"quit;\n")
            proc.wait(timeout=0.5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
    for stream in (proc.stdin, proc.stdout):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


atexit.register(_close_session)


def _get_session(binary: str, env: dict[str, str]) -> _SingularSession:
    global _SESSION
    pid = os.getpid()
    if _SESSION is not None and (
        _SESSION.pid != pid
        or _SESSION.binary != binary
        or _SESSION.proc.poll() is not None
        or _SESSION.queries >= _MAX_SESSION_QUERIES
    ):
        _close_session(force=False)
    if _SESSION is None:
        proc = subprocess.Popen(
            [binary, "-q", "--no-rc"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        os.set_blocking(proc.stdin.fileno(), False)
        os.set_blocking(proc.stdout.fileno(), False)
        session = _SingularSession(pid=pid, binary=binary, proc=proc)
        try:
            ok, output = session.query(
                'option(redSB);\nsystem("--ticks-per-sec", 1000);\nprint("NDG_READY");\n',
                "NDG_READY",
                timeout=5.0,
            )
            if not ok:
                raise RuntimeError(
                    f"Singular initialization timed out: {output[-500:]}"
                )
        except Exception:
            _SESSION = session
            _close_session(force=True)
            raise
        _SESSION = session
    return _SESSION


@lru_cache(maxsize=1)
def _command():
    prefix = os.environ.get("DISCOVERY_EXPERIMENTAL_SINGULAR_PREFIX")
    home = (
        Path(prefix).expanduser() if prefix else Path(sys.prefix) / "share/ndg-singular"
    )
    packaged = home / "usr/bin/Singular"
    env = os.environ.copy()
    if packaged.is_file():
        binary = str(packaged)
        libraries = home / "usr/lib/x86_64-linux-gnu"
        env["LD_LIBRARY_PATH"] = f"{libraries}:{env.get('LD_LIBRARY_PATH', '')}"
        env["SINGULARPATH"] = str(home / "usr/share/singular/LIB")
        env["SINGULAR_PROCS_DIR"] = str(libraries / "singular/MOD")
    elif prefix:
        raise FileNotFoundError(f"Singular executable missing at {packaged}")
    else:
        binary = shutil.which("Singular")
        if binary is None:
            raise FileNotFoundError(
                "Install Singular or set DISCOVERY_EXPERIMENTAL_SINGULAR_PREFIX"
            )
    return binary, env


class _SingularPrinter(StrPrinter):
    def _print_Integer(self, expression):
        return str(fmpz(int(expression)))


def _polynomial_text(expression):
    return _SingularPrinter().doprint(expression).replace("**", "^")


_cached_polynomial_text = lru_cache(maxsize=32768)(_polynomial_text)


def polynomial_text(expression):
    if isinstance(expression, fmpz_mpoly):
        return str(expression)
    if isinstance(expression, Expr):
        return _cached_polynomial_text(expression)
    return _polynomial_text(expression)


def search(
    inputs,
    variables,
    target,
    factors,
    required_count,
    basis,
    seconds,
    *,
    sat_eligible=None,
):
    binary, env = _command()
    session = _get_session(binary, env)
    vars_text = ",".join(map(str, variables))
    inputs_text = ",".join(map(polynomial_text, inputs))
    factors_text = ",".join(map(polynomial_text, factors)) or "1"
    goal_text = polynomial_text(target)
    sat_ok_list = (
        [1] * len(factors)
        if sat_eligible is None
        else [1 if flag else 0 for flag in sat_eligible]
    )
    sat_ok_text = ",".join(map(str, sat_ok_list)) or "0"

    def run_once(initial_basis_text, emit_basis, timeout_budget):
        session.seq += 1
        session.queries += 1
        marker = f"NDG_DONE_{session.seq}"
        values = {
            "VARS": vars_text,
            "INPUTS": inputs_text,
            "INITIAL_BASIS": initial_basis_text,
            "FACTORS": factors_text,
            "SAT_OK": sat_ok_text,
            "GOAL": goal_text,
            "NREQ": str(required_count),
            "NFACT": str(len(factors)),
            "MAXSAT": "48",
            "MAXMS": str(max(10, int(timeout_budget * 800))),
            "EMIT_BASIS": "1" if emit_basis else "0",
            "DONE_MARKER": marker,
        }
        source = _PROGRAM
        for name, value in values.items():
            source = source.replace(f"@{name}@", value)
        try:
            completed, output = session.query(source, marker, timeout=timeout_budget)
        except EOFError as exc:
            _close_session(force=True)
            rc = session.proc.poll()
            raise RuntimeError(f"Singular failed ({rc}): {str(exc)[-500:]}") from exc
        except OSError as exc:
            _close_session(force=True)
            raise RuntimeError(f"Singular I/O failed: {exc}") from exc
        if not completed:
            _close_session(force=True)
            return "backend_timeout", None
        if "? error occurred" in output:
            _close_session(force=True)
            raise RuntimeError(f"Singular error: {output[-500:]}")
        fields = dict(re.findall(r"^NDG_([A-Z_0-9]+):(.*)$", output, re.MULTILINE))
        return fields.get("STATUS"), (fields, output)

    initial_text = ",".join(map(polynomial_text, basis)) if basis else "slimgb(ndg_I)"
    verdict, payload = run_once(initial_text, not basis, max(0.01, float(seconds)))
    if payload is None:
        return verdict, None
    fields, output = payload

    if verdict == "sat_timeout":
        return "backend_timeout", None
    if verdict == "unproved":
        return "unproved", None
    if verdict == "inconsistent":
        return "inconsistent_premises", None
    if verdict != "certified":
        _close_session(force=True)
        raise RuntimeError(
            f"Unexpected Singular verdict: {verdict!r} in {output[-500:]}"
        )
    return "certified", fields
