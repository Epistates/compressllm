"""Journal routing tests without cached histories or native binaries."""
import json
import unittest
from unittest.mock import Mock, patch

from research.scripts.lineage_replay import Revision, resolve, revisions, select


HEAD = dict(branch=0, id=9)


def page(*rows, through=9, stop=None, head=HEAD):
    text = "".join(json.dumps(dict(id=i, edits=edits)) + "\n" for i, edits in rows)
    return dict(text=text, through=through, stop=stop, head=head)


CREATE = dict(op="create", path="draft")
WRITE = dict(op="replace", path="draft")
DELETE = dict(op="delete", path="draft")


class LineageTests(unittest.TestCase):
    def test_batches_are_atomic_and_pagination_tracks_non_edit_gaps(self):
        call = Mock(side_effect=[
            page((1, [CREATE]), (3, [WRITE, WRITE]), through=5, stop="page_limit"),
            page((6, [dict(op="delete", path="other")]), (8, [WRITE])),
        ])
        result = revisions(call, HEAD, "draft")
        self.assertEqual(result, dict(previous=Revision("draft", 3), current=Revision("draft", 8)))
        self.assertEqual([c.kwargs["after"] for c in call.call_args_list], [0, 5])

    def test_creation_starts_a_new_lineage_even_in_one_batch(self):
        for edits, expected in [([DELETE], {}), ([DELETE, CREATE], dict(current=Revision("draft", 4))),
                                ([{"op": "rename", "from": "draft", "to": "other"}], {})]:
            call = Mock(return_value=page((1, [CREATE]), (4, edits)))
            self.assertEqual(revisions(call, HEAD, "draft"), expected)

    def test_incomplete_or_changed_delta_never_implies_current(self):
        for bad in (page(through=3, stop="budget"), page((4, [WRITE]), stop="sensitivity"),
                    page((4, [WRITE]), through=7), page((4, [WRITE]), head=dict(branch=1, id=9)),
                    page((4, [WRITE]), (4, [WRITE])), page((10, [WRITE]))):
            call = Mock(side_effect=[page((1, [CREATE]), through=3, stop="budget"), bad])
            self.assertEqual(revisions(call, HEAD, "draft"), {})

    def test_race_during_archive_read_invalidates_the_entire_answer(self):
        call = Mock(side_effect=[page((1, [CREATE])), "old", dict(branch=0, id=10)])
        with patch("research.scripts.lineage_replay.recalled_draft", return_value="old"):
            result = resolve(call, HEAD, "draft", ["#1"], {"#1": Revision("draft", 1)})
        self.assertEqual(result, {})

    def test_independent_receipt_and_byte_checks(self):
        rev = Revision("draft", 3)
        archive = {"#1": "α\r\n", "#3": "α\n"}
        receipts = {"#1": Revision("other", 3), "#3": rev}
        result = select(rev, "α\r\n", archive, receipts)
        self.assertEqual(result, dict(content="#1", receipt="#3", checked=None, agreement=None))
        self.assertEqual(select(rev, "α\n", archive, receipts)["agreement"], "#3")
        receipts["#1"] = rev
        self.assertIsNone(select(rev, "α\n", archive, receipts)["checked"])

    def test_identical_content_cannot_verify_the_delivery_identity(self):
        rev = Revision("draft", 3)
        archive = {"#1": "same", "#3": "same"}
        for handle in archive:
            result = select(rev, "same", archive, {handle: rev})
            self.assertEqual(result, dict(content=None, receipt=handle, checked=handle, agreement=None))
