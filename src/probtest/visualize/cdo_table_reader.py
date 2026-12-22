"""
This module provides a command-line interface (CLI) for processing and
displaying data from a CSV file.
"""

import click
import pandas as pd

from probtest.util.click_util import CommaSeparatedInts, CommaSeparatedStrings, cli_help
from probtest.util.dataframe_ops import parse_probtest_stats

pd.set_option("expand_frame_repr", False)


@click.command()
@click.option(
    "--variables",
    type=CommaSeparatedStrings(),
    help=cli_help["variables"],
)
@click.option(
    "--file-id",
    type=CommaSeparatedStrings(),
    help=cli_help["file_id"],
)
@click.option(
    "--times",
    type=CommaSeparatedInts(),
    help=cli_help["times"],
)
@click.option(
    "--histogram/--no-histogram",
    is_flag=True,
    help=cli_help["histogram"],
)
@click.option(
    "--cdo-table-file",
    help=cli_help["cdo_table_file"],
)
def cdo_table_reader(variables, file_id, times, histogram, cdo_table_file):
    variables = variables if variables else slice(None)

    if file_id:  # untested code
        file_ids = [
            f"{file_type}:{file_pattern}" for file_type, file_pattern in file_id
        ]
    else:
        file_ids = slice(None)

    times = times if times else slice(None)
    hist = slice(None) if histogram else "rel_diff"

    df = parse_probtest_stats(cdo_table_file, index_col=[0, 1])
    sub_df = df.loc[(file_ids, variables), (times, hist)]

    print(sub_df)
