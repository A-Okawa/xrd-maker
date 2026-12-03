"""Colour groups: one graph of many patterns, each group with its own shades or a single colour.

The case asked for: 10 patterns in 4 groups, one black, one yellow, four in shades of blue and four
in shades of vermilion. Shades are spread over each group's visible patterns in display order.
All data here are small synthetic patterns written by the test (not measured data).
"""

import json
from pathlib import Path
import sys
import unittest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
from palettes import palette_sequence
from project_io import ProjectError, clean_settings, decode_project, encode_project
import test_xrd_regressions as regression

# Ten synthetic patterns (s01 … s10), so that file order is display order.
TEN = {f"s{k:02d}.xy": f"10 {k}\n20 {k + 4}\n30 {k + 1}\n40 {k}\n".encode() for k in range(1, 11)}
# The groups of the request: 1 black, 1 yellow, 4 blue shades, 4 vermilion shades.
REQUESTED = {**{"grp_0": 1, "grp_1": 2}, **{f"grp_{i}": 3 for i in range(2, 6)}, **{f"grp_{i}": 4 for i in range(6, 10)}}
EXPECTED = ["#000000", "#A88600"] + palette_sequence("blues", 4, False, 0) + palette_sequence("oranges", 4, False, 0)


def run_app(extra=None, files=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(regression.ui_test_source(), default_timeout=120)
    state = {"authenticated": True, "lang_radio": "日本語", "_xrd_bytes": dict(files or TEN),
             "_cif_bytes": {}, "_pdf_bytes": {}, "show_panel": True}
    state.update(extra or {})
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    return at


def colors(at, n=10):
    return [at.session_state[f"xrd_color_{i}"] for i in range(n)]


def press(at, label):
    # These buttons have no key, so they are found by their label.
    next(b for b in at.button if b.label == label).click().run()


def reapply(at):
    press(at, "色を当てはめ直す")


class ColorGroupTests(unittest.TestCase):
    def assertNoException(self, at):
        self.assertFalse(at.exception, [e.message for e in at.exception])

    def test_off_by_default_without_group_controls(self):
        at = run_app()
        self.assertNoException(at)
        self.assertFalse(at.checkbox(key="color_groups").value)
        self.assertFalse([n for n in at.number_input if n.key == "color_group_count"])
        self.assertFalse([r for r in at.radio if str(r.key).startswith("grp_")])

    def test_ten_patterns_in_four_groups_black_yellow_blues_vermilions(self):
        at = run_app()
        at.checkbox(key="color_groups").check().run()
        self.assertNoException(at)
        # Turned on for the first time: spread over 4 groups in display order (3, 2, 3, 2).
        self.assertEqual([at.session_state[f"grp_{i}"] for i in range(10)], [1, 1, 1, 2, 2, 3, 3, 3, 4, 4])
        self.assertEqual(at.number_input(key="color_group_count").value, 4)
        self.assertEqual([at.selectbox(key=f"group_scheme_{g}").value for g in range(1, 5)],
                         ["solid", "solid", "blues", "oranges"])
        # Assign the groups of the request with the radio rows.
        for key, value in REQUESTED.items():
            if at.session_state[key] != value:
                at.radio(key=key).set_value(value).run()
        self.assertNoException(at)
        self.assertEqual(colors(at), EXPECTED)
        report = at.session_state["_regression_report"]
        drawn = {label: color for label, color, _, _ in report["main_lines"]}
        self.assertEqual([drawn[f"s{k:02d}"].upper() for k in range(1, 11)], [c.upper() for c in EXPECTED])
        self.assertEqual([c.upper() for _, c, _, _ in report["preview_lines"][:10]], [c.upper() for c in EXPECTED])
        captions = [s.label for s in at.selectbox if str(s.key).startswith("group_scheme_")]
        self.assertEqual(captions, ["グループ 1（1 本）", "グループ 2（1 本）", "グループ 3（4 本）", "グループ 4（4 本）"])
        settings = report["session"]["settings"]
        self.assertIs(settings["color_groups"], True)
        self.assertEqual({k: settings[k] for k in REQUESTED}, REQUESTED)

    def test_hidden_patterns_reverse_and_display_order(self):
        at = run_app({"color_groups": True, **REQUESTED, "vis_3": False})
        reapply(at)
        self.assertNoException(at)
        blues = palette_sequence("blues", 3, False, 0)
        self.assertEqual([at.session_state[f"xrd_color_{i}"] for i in (2, 4, 5)], blues)    # the 3 shown
        at.checkbox(key="palette_reverse").check().run()
        self.assertEqual([at.session_state[f"xrd_color_{i}"] for i in (6, 7, 8, 9)],
                         palette_sequence("oranges", 4, True, 0))
        # Display order decides the shades within a group: pattern 9 first, then 6, 7, 8.
        at = run_app({"color_groups": True, **REQUESTED, "ord_9": 7, "ord_6": 8, "ord_7": 9, "ord_8": 10})
        reapply(at)
        shades = palette_sequence("oranges", 4, False, 0)
        self.assertEqual([at.session_state[f"xrd_color_{i}"] for i in (9, 6, 7, 8)], shades)

    def test_single_colour_scheme_count_and_spread_button(self):
        at = run_app({"color_groups": True, **REQUESTED})
        reapply(at)
        at.selectbox(key="group_scheme_3").set_value("solid").run()
        self.assertNoException(at)
        at.color_picker(key="group_color_3").pick("#009E73").run()
        self.assertEqual(colors(at)[2:6], ["#009E73"] * 4)
        at.selectbox(key="group_scheme_2").set_value("greens").run()
        self.assertEqual(colors(at)[1], palette_sequence("greens", 1, False, 0)[0])
        # Three groups: group 4 folds into group 3 (now one colour for all eight).
        at.number_input(key="color_group_count").set_value(3).run()
        self.assertNoException(at)
        self.assertEqual(at.session_state["grp_9"], 3)
        self.assertEqual(colors(at)[2:], ["#009E73"] * 8)
        press(at, "表示順でグループに振り分ける")
        self.assertEqual([at.session_state[f"grp_{i}"] for i in range(10)], [1, 1, 1, 1, 2, 2, 2, 3, 3, 3])

    def test_turning_groups_off_returns_to_the_palette(self):
        at = run_app({"color_groups": True, **REQUESTED, "palette": "blues"})
        reapply(at)
        at.checkbox(key="color_groups").uncheck().run()
        self.assertNoException(at)
        self.assertEqual(colors(at), palette_sequence("blues", 10, False, 0))
        self.assertEqual(at.session_state["grp_2"], 3)         # the groups are kept for next time
        at.checkbox(key="color_groups").check().run()
        self.assertEqual(colors(at), EXPECTED)

    def test_references_keep_their_colours_unless_the_palette_is_applied(self):
        at = run_app({"color_groups": True, **REQUESTED, "_cif_bytes": {"cif1.cif": b"VALID"}})
        reapply(at)
        self.assertNoException(at)
        self.assertEqual(at.session_state["cif_color_0"], "#000000")
        self.assertEqual(colors(at), EXPECTED)

    def test_columns_and_groups_together(self):
        at = run_app({"color_groups": True, **REQUESTED, "panel_columns": 2,
                      **{f"col_{i}": 1 + (i >= 5) for i in range(10)}})
        reapply(at)
        self.assertNoException(at)
        self.assertEqual(colors(at), EXPECTED)                 # groups take precedence over column palettes
        self.assertFalse([c for c in at.checkbox if c.key == "palette_per_column"])


class GroupSettingsTests(unittest.TestCase):
    def test_settings_validate_and_round_trip(self):
        settings = {"color_groups": True, "color_group_count": 4, "group_scheme_1": "solid",
                    "group_color_1": "#000000", "group_scheme_2": "solid", "group_color_2": "#A88600",
                    "group_scheme_3": "blues", "group_scheme_4": "oranges", **REQUESTED}
        self.assertEqual(clean_settings(settings), settings)
        raw = encode_project(dict(TEN), {}, {}, settings)
        self.assertEqual(decode_project(raw)["settings"], settings)
        for bad in ({"grp_0": 0}, {"grp_0": 7}, {"grp_0": 1.0}, {"group_scheme_1": "rainbow"},
                    {"group_color_2": "yellow"}, {"color_group_count": 1}, {"color_group_count": 7},
                    {"color_groups": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(ProjectError):
                clean_settings(bad)

    def test_project_reopens_with_the_groups(self):
        at = run_app({"color_groups": True, **REQUESTED})
        reapply(at)
        saved = at.session_state["_regression_report"]["session"]
        at2 = run_app({key: value for key, value in saved["settings"].items() if key != "lang_radio"})
        self.assertFalse(at2.exception)
        self.assertEqual(colors(at2), EXPECTED)

    def test_older_projects_have_no_groups(self):
        old = json.loads(encode_project({"a.xy": b"10 1\n"}, {}, {}, {"palette": "blues"}))
        self.assertNotIn("color_groups", decode_project(json.dumps(old).encode())["settings"])


if __name__ == "__main__":
    unittest.main()
