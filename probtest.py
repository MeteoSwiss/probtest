#!/usr/bin/env python
"""
Command-line interface (CLI) for the probabilistic testing and analysis tool.

This script uses the Click library to define a command-line interface for
various subcommands related to probabilistic testing, performance analysis, and
visualization.
"""

import click
import matplotlib

from engine.check import check
from engine.fof_compare import fof_compare
from engine.init import init
from engine.performance import performance
from engine.performance_check import performance_check
from engine.perturb import perturb
from engine.run_ensemble import run_ensemble
from engine.select_members import select_members
from engine.stats import stats
from engine.tolerance import tolerance
from util.click_util import load_defaults
from util.log_handler import initialize_logger
from visualize.check_plot import check_plot
from visualize.performance_meta_data import performance_meta_data
from visualize.performance_plot import performance_plot

matplotlib.use("Agg")

# pylint: disable=no-value-for-parameter


@click.group()
@click.option(
    "--log-level",
    type=str,
    default="INFO",
    help="Set the logging verbosity. "
    "Available levels: DEBUG, INFO, WARNING, ERROR, CRITICAL",
)
@click.option("--log-file", type=str, default="probtest.log")
@click.pass_context
def cli(ctx: click.Context, log_level: str, log_file: str) -> None:
    """Probtest: Python suite for testing weather and climate models."""
    initialize_logger(log_level=log_level.upper(), log_file=log_file)
    subcommand = ctx.invoked_subcommand
    # Load defaults from the config file. Sections are matched by prefix, so
    # run-ensemble reads "run" and then "run-ensemble", the latter taking precedence.
    # init creates the config file, so it must not read defaults from it.
    if subcommand != "init":
        defaults = load_defaults(subcommand.split("-"))
        ctx.default_map = {subcommand: defaults}


cli.add_command(init)
cli.add_command(perturb)
cli.add_command(stats)
cli.add_command(check)
cli.add_command(tolerance)
cli.add_command(select_members)
cli.add_command(run_ensemble)
cli.add_command(performance)
cli.add_command(check_plot)
cli.add_command(performance_plot)
cli.add_command(performance_meta_data)
cli.add_command(performance_check)
cli.add_command(fof_compare)


if __name__ == "__main__":
    cli()
