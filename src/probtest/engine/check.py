"""
CLI for Checking Data Files with Tolerances

This module defines a CLI to compare two data files (reference and current)
against specified tolerances.
It utilizes utility functions for testing statistical and fof files with
tolerances and computing divergence between DataFrames.
"""

import json
import sys

import click

from probtest.util.click_util import CommaSeparatedStrings, cli_help
from probtest.util.dataframe_ops import check_file_with_tolerances, compute_division
from probtest.util.log_handler import log_dataframe, logger
from probtest.util.utils import FileInfo, expand_fof


@click.command()
@click.option(
    "--reference-files",
    type=CommaSeparatedStrings(),
    help=cli_help["reference_files"],
    default=None,
)
@click.option(
    "--current-files",
    type=CommaSeparatedStrings(),
    help=cli_help["current_files"],
    default=None,
)
@click.option(
    "--tolerance-files",
    type=CommaSeparatedStrings(),
    help=cli_help["tolerance_files_input"],
    default=None,
)
@click.option("--factor", type=float, help=cli_help["factor"])
@click.option(
    "--fof-types",
    type=CommaSeparatedStrings(),
    default="",
    help=cli_help["fof_types"],
)
@click.option(
    "--rules",
    default="{}",
    help=cli_help["rules"],
)
@click.option(
    "--verbose",
    is_flag=True,
    help=cli_help["verbose"],
)
def check(
    reference_files,
    current_files,
    tolerance_files,
    factor,
    fof_types,
    rules: str,
    verbose: bool,
):  # pylint: disable=too-many-positional-arguments

    parsed_rules = json.loads(rules)

    zipped = zip(reference_files, current_files, tolerance_files)

    expanded_zip = expand_fof(zipped, fof_types)

    all_out = True

    for reference_file, current_file, tolerance_file in expanded_zip:

        out, err, tol = check_file_with_tolerances(
            tolerance_file,
            FileInfo(reference_file),
            FileInfo(current_file),
            factor,
            rules=parsed_rules,
        )

        if out:
            logger.info("RESULT: check PASSED for %s", current_file)
        else:
            logger.info("RESULT: check FAILED for %s", current_file)
            log_dataframe(logger, "Differences", err, verbose=verbose)
            log_dataframe(logger, "\nTolerances", tol, verbose=verbose)

            err_rel_tol = compute_division(err, tol)
            err_above_tol = (err_rel_tol - 1.0).clip(lower=0.0)
            log_dataframe(
                logger,
                "\nError relative to tolerance: " + "Differences / Tolerances",
                err_rel_tol,
                verbose=verbose,
            )
            log_dataframe(
                logger,
                "\nNormalized error above tolerance: "
                + "max((Differences - Tolerances) / Tolerances, 0)",
                err_above_tol,
                verbose=verbose,
            )
            all_out = False

    sys.exit(0 if all_out else 1)
