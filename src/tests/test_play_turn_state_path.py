"""Witness test: play_turn.py's state file path must work on Windows too.

The owner works on Windows. `play_turn.py` used to keep its state in the
hardcoded POSIX path "/tmp/chess_turn_state.fen". On Windows that resolves
to "\\tmp\\chess_turn_state.fen" on the current drive -- the directory does
not exist, so save_board() raises FileNotFoundError after the first move
(and load_board() silently starts a fresh board on every call).

This test does not import play_turn (which pulls in torch): it reads the
module-level STATE_FILE expression from the source and evaluates it under
Windows path semantics (ntpath + a Windows-style temp directory). On the
old literal the result has no drive and the test is red; on
tempfile.gettempdir() it is a proper drive-qualified path.

Usage (from src/, inside the venv):
    python3 -m unittest discover -s tests -p "test_*.py" -v
"""
import ast
import ntpath
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
PLAY_TURN = SRC_DIR / "chess_zero" / "agent" / "play_turn.py"


def state_file_expression():
    tree = ast.parse(PLAY_TURN.read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "STATE_FILE"
        ):
            return node.value
    raise AssertionError("STATE_FILE assignment not found in play_turn.py")


class PlayTurnStatePathTests(unittest.TestCase):
    WINDOWS_TEMP = r"C:\Users\owner\AppData\Local\Temp"

    def evaluate_as_windows(self):
        windows_temp = self.WINDOWS_TEMP

        class WindowsOs:
            path = ntpath
            name = "nt"

        class WindowsTempfile:
            @staticmethod
            def gettempdir():
                return windows_temp

        code = compile(ast.Expression(state_file_expression()), str(PLAY_TURN), "eval")
        return eval(code, {"__builtins__": {}}, {"os": WindowsOs, "tempfile": WindowsTempfile})

    def test_state_file_is_drive_qualified_on_windows(self):
        value = self.evaluate_as_windows()
        drive, _ = ntpath.splitdrive(value)
        self.assertNotEqual(drive, "", f"state path has no drive on Windows: {value!r}")

    def test_state_file_lives_in_the_windows_temp_directory(self):
        value = self.evaluate_as_windows()
        self.assertEqual(ntpath.dirname(value), self.WINDOWS_TEMP)
        self.assertEqual(ntpath.basename(value), "chess_turn_state.fen")

    def test_no_hardcoded_posix_temp_path_in_source(self):
        text = PLAY_TURN.read_text(encoding="utf-8")
        self.assertNotIn('"/tmp/', text)


if __name__ == "__main__":
    unittest.main()
