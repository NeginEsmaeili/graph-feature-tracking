"""Progress messages (src/logs.py): setup_logging shows the pipeline's messages at the chosen
level, as plain text on standard output, and never prints a message twice.
"""
import logging

import pytest

from src.logs import setup_logging


@pytest.fixture(autouse=True)
def fresh_logger():
    # each test starts without any set-up of the "src" logger, and the old set-up is put back after
    logger = logging.getLogger("src")
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    logger.handlers.clear()
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


def test_info_shows_progress_but_not_details(capsys):
    setup_logging("INFO")
    log = logging.getLogger("src.stage1")
    log.info("Stage 1 completed")
    log.debug("one line per worker task")
    assert capsys.readouterr().out == "Stage 1 completed\n"


def test_debug_also_shows_details(capsys):
    setup_logging("DEBUG")
    logging.getLogger("src.stage2").debug("[chunk 1/4]")
    assert capsys.readouterr().out == "[chunk 1/4]\n"


def test_warning_hides_progress(capsys):
    setup_logging("WARNING")
    log = logging.getLogger("src.stage3")
    log.info("[3A] lineage assigned")
    log.warning("No time-step pairs to process.")
    assert capsys.readouterr().out == "No time-step pairs to process.\n"


def test_calling_it_again_changes_the_level_without_printing_twice(capsys):
    setup_logging("WARNING")
    setup_logging("INFO")
    logging.getLogger("src.neo4j_client").info("Indexes ready: Time")
    assert capsys.readouterr().out == "Indexes ready: Time\n"
