"""serve/test_control_token_coverage.py - special-token injection is closed over the WHOLE vocabulary, not just
the handful of literals hardcoded in LITERAL_TAGS.

    python3 -m unittest serve.test_control_token_coverage -v

A model's chat template and its tokenizer both know control strings: the turn markers the template writes and the
special tokens the tokenizer matches.  A user message carrying one of those strings must reach the engine as
ordinary text, or it opens or ends a turn, or takes the place of a marker the template writes itself.

Two guards.  The first reads a real pack's `token_type.json` and requires every type-3 (CONTROL) and type-4
(USER_DEFINED) literal to be present in `literal_tags()`: type 4 is matched by the tokenizer with or without
parse_special, so only the hardcoded LITERAL_TAGS cover it; type 3 comes in through `control_tokens`.  Missing
either class is a hole, and this test is the one that would have caught it.  The second encodes a message that
quotes every kind of literal and requires the ids to come back as ordinary bytes.

The audit also runs standalone on a pack the test suite cannot find:

    python3 serve/test_control_token_coverage.py /path/to/a/pack
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import strata_tokenizer as ST  # noqa: E402
from serve.frontend import LITERAL_TAGS, literal_tags, mark_think_literals, unmark_think_literals  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Four literals taken from the table itself, so the test needs no escaped newline in its own source.
LITS = sorted(LITERAL_TAGS)[:4]
TURN_START, TURN_END, THINK_END, TOOL_END = LITS
def _vocab(d: Path):
    """The full vocabulary, not just the added tokens: tokenizer.json's added_tokens is a handful and
    token_type.json addresses all 248,320 slots, so the two must come from one source."""
    for name in ("vocab.json", "tokenizer.json"):
        p = d / name
        if not p.exists():
            continue
        raw = json.loads(p.read_text())
        if isinstance(raw, dict) and "added_tokens" in raw:
            raw = raw["added_tokens"]
        if isinstance(raw, list):
            return [t["content"] if isinstance(t, dict) else str(t) for t in raw]
        return list(raw.keys())
    raise FileNotFoundError(f"no vocabulary in {d}")


def audit_pack(pack: Path):
    """(gap_a, gap_b, special) for one pack.  gap_a: type-3 literals that literal_tags() does not mark.
    gap_b: type-4 literals that LITERAL_TAGS does not mark - they are matched with or without parse_special, so
    nothing else can cover them.  special: {literal: type} for the two classes."""
    d = pack / "tokenizer"
    names = _vocab(d)
    types = json.loads((d / "token_type.json").read_text())
    if len(names) != len(types):
        raise ValueError(f"{pack}: {len(names)} tokens against {len(types)} token types")
    special = {names[i]: t for i, t in enumerate(types) if t in (3, 4)}
    tok = ST.Tokenizer(names, [], types)
    tags = literal_tags(list(tok.control_tokens))
    gap_a = sorted(t for t, ty in special.items() if ty == 3 and t not in tags)
    gap_b = sorted(t for t, ty in special.items() if ty == 4 and t not in tags)
    return gap_a, gap_b, special


def _packs():
    """Every pack this checkout knows about, so the audit follows the model in rather than a fixed path."""
    base = ROOT / "data/packs"
    out = sorted(base.glob("*/tokenizer")) if base.is_dir() else []
    out += sorted((ROOT / "dist/_stage").glob("*/data/packs/*/tokenizer"))
    seen, packs = set(), []
    for t in out:                                   # the pack, not its tokenizer folder
        if t.parent not in seen and (t / "token_type.json").exists():
            seen.add(t.parent)
            packs.append(t.parent)
    return packs


class ControlTokenCoverage(unittest.TestCase):
    def test_a_pack_leaves_no_literal_unmarked(self):
        packs = _packs()
        if not packs:
            self.skipTest("no pack with a token_type.json; run this file on a pack path instead")
        for pack in packs:
            with self.subTest(pack=str(pack)):
                gap_a, gap_b, special = audit_pack(pack)
                n3 = sum(1 for ty in special.values() if ty == 3)
                n4 = sum(1 for ty in special.values() if ty == 4)
                self.assertTrue(n3 or n4, f"{pack}: no type-3/type-4 literals to check")
                self.assertEqual(gap_a, [], f"{pack}: type-3 literals the marks do not cover: {gap_a}")
                self.assertEqual(gap_b, [], f"{pack}: type-4 literals LITERAL_TAGS does not cover: {gap_b}")

    def test_every_literal_channel_ends_up_as_ordinary_text(self):
        """End to end, over both channels: a user message that quotes every kind of control literal is encoded
        as plain bytes - the type-3 ones through control_tokens, the type-4 ones through LITERAL_TAGS."""
        b2u = ST.bytes_to_unicode()
        literals = list(LITS)
        for tail in ([3, 3, 3, 3], [4, 4, 4, 4], [3, 3, 4, 4]):
            with self.subTest(types=tail):
                names = [b2u[b] for b in range(256)] + literals
                tok = ST.Tokenizer(names, [], [1] * 256 + tail)
                tags = literal_tags(list(tok.control_tokens))
                text = "the file says " + " and ".join(literals) + " here"
                msgs, _, _ = mark_think_literals([{"role": "user", "content": text}], None, tags)
                prompt, plain = unmark_think_literals(msgs[0]["content"], tags)
                self.assertEqual(tok.encode(prompt, parse_special=True, plain=plain), [*text.encode()])

    def test_an_uncovered_type4_literal_is_reported_not_swallowed(self):
        """The guard must be able to fail.  A tokenizer whose type-4 literal is not in LITERAL_TAGS is a hole,
        because nothing else matches it for you: the audit has to name it."""
        import tempfile
        b2u = ST.bytes_to_unicode()
        extra = "<|gap|>"
        self.assertNotIn(extra, LITERAL_TAGS, "the fixture must be a literal nothing covers")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "tokenizer"
            d.mkdir()
            names = [b2u[b] for b in range(256)] + [TURN_START, extra]
            (d / "vocab.json").write_text(json.dumps({n: i for i, n in enumerate(names)}))
            (d / "token_type.json").write_text(json.dumps([1] * 256 + [3, 4]))
            gap_a, gap_b, special = audit_pack(d.parent)
            self.assertEqual(gap_a, [], "type 3 is covered by control_tokens")
            self.assertEqual(gap_b, [extra], "an uncovered type-4 literal must be reported as a gap")
            self.assertEqual(special, {TURN_START: 3, extra: 4})
        self.assertIn(THINK_END, LITERAL_TAGS, "the type-4 channel is the hardcoded table")


def main():
    if len(sys.argv) > 1:                               # standalone audit of a named pack
        pack = Path(sys.argv[1])
        gap_a, gap_b, special = audit_pack(pack)
        n3 = sum(1 for ty in special.values() if ty == 3)
        n4 = sum(1 for ty in special.values() if ty == 4)
        print(f"{pack}")
        print(f"  type-3 CONTROL: {n3}   type-4 USER_DEFINED: {n4}")
        print(f"  uncovered type-3: {[repr(t) for t in gap_a] or 'none'}")
        print(f"  uncovered type-4: {[repr(t) for t in gap_b] or 'none'}")
        return 0 if not (gap_a or gap_b) else 1
    return unittest.main()


if __name__ == "__main__":
    sys.exit(main())
