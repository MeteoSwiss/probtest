"""
CLI for running ensembles

This module provides a command-line interface (CLI) for running ensemble
simulations with perturbed configurations.
It allows users to execute a series of simulation runs by modifying the run
scripts with specified perturbations and managing job submissions.
"""

import os
import re
import subprocess
import time
from pathlib import Path
from typing import List, Optional

import click

from probtest.util.click_util import CommaSeparatedInts, CommaSeparatedStrings, cli_help
from probtest.util.log_handler import logger
from probtest.util.utils import get_seed_from_member_id, prepend_type_to_member_id


# replace an assignment statement (left=*right* to left=new)
# "right" is used here to identify multiple assignments of "left"
def replace_assignment(line, left, right_new, right_old, seed):
    if line.strip().startswith("#") or (left not in line):
        return line

    # make sure this is a regular assign statement (X = Y)
    split = line.split("=")
    if len(split) != 2:
        return line

    lhs, rhs = split
    lhs = lhs.strip()
    rhs = rhs.strip()

    if right_old and (right_old not in rhs):
        return line

    if lhs != left:
        return line

    right_new = right_new.format(seed=seed)

    out_line = f"{left}={right_new}\n"
    logger.info("generating new line: %s", out_line.replace("\n", ""))
    return out_line


# replace all strings matching "old" substring by "new" substring
def replace_string(line, old, new):
    out_line = re.sub(old, new, line) if old in line else line
    return out_line


def prepare_perturbed_run_script(  # pylint: disable=too-many-positional-arguments
    runscript: str,
    perturbed_runscript: str,
    experiment_name: str,
    modified_experiment_name: str,
    lhs: List[str],
    rhs_new: List[str],
    rhs_old: Optional[List],
    seed: int,
) -> None:
    """
    Prepare a `perturbed_runscript` by copying `runscript` and replacing
    namelist values and experiment names.
    Raises RuntimeError if no lines are modified.
    """

    modified = False  # Track if any line was changed

    with open(runscript, "r", encoding="utf-8") as in_file:
        with open(perturbed_runscript, "w", encoding="utf-8") as out_file:

            if rhs_old is None:
                rhs_old = [None] * len(rhs_new)
            if 1 == len(rhs_old) < len(rhs_new) and rhs_old[0] == "None":
                rhs_old = [None] * len(rhs_new)
            rhs_old = [None if r == "None" else r for r in rhs_old]

            # only modify namelist if lhs,rhs_old or rhs_new are not equal None
            if any(
                any(item is not None for item in entry)
                for entry in [lhs, rhs_old, rhs_new]
            ):
                for line in in_file:
                    out_line = line
                    # replace input directory with the ones given in config file
                    for lh, rh_old, rh_new in zip(lhs, rhs_old, rhs_new):
                        out_line = replace_assignment(line, lh, rh_new, rh_old, seed)
                        # replace first match
                        if out_line != line:
                            modified = True
                            break

                    # rename the experiment name
                    if line == out_line:
                        out_line = replace_string(
                            line, experiment_name, modified_experiment_name
                        )

                    out_file.write(out_line)
            else:
                out_file.write(in_file.read())

            if not modified:
                raise RuntimeError(
                    f"No lines were modified in the runscript '{perturbed_runscript}'. "
                    f"Check lhs({lhs}) and rhs_new({rhs_new}) values "
                    f"or experiment names({experiment_name})."
                )

            logger.info("writing model run script to: %s", perturbed_runscript)


def append_job(job, job_list, parallel):
    p = subprocess.Popen(job)  # pylint: disable=consider-using-with
    if not parallel:
        try:
            time.sleep(5)
            p.wait()
            check_job_returncode(p)
        finally:
            p.kill()
    else:
        job_list.append(p)


def finalize_jobs(job_list, dry, parallel):
    if parallel and not dry:
        last_exception = None
        for job in job_list:
            job.communicate()
            try:
                check_job_returncode(job)
            except subprocess.CalledProcessError as e:
                logger.error(e)
                last_exception = e
        if last_exception:
            raise last_exception


def check_job_returncode(job):
    """Test job return code."""
    if job.returncode != 0:
        raise subprocess.CalledProcessError(returncode=job.returncode, cmd=job.args)


@click.command()
@click.option(
    "--run-dir",
    help=cli_help["run_dir"],
)
@click.option(
    "--perturbed-run-dir",
    help=cli_help["perturbed_run_dir"],
)
@click.option(
    "--run-script-name",
    help=cli_help["run_script_name"],
)
@click.option(
    "--perturbed-run-script-name",
    help=cli_help["perturbed_run_script_name"],
)
@click.option(
    "--experiment-name",
    help=cli_help["experiment_name"],
)
@click.option(
    "--perturbed-experiment-name",
    help=cli_help["perturbed_run_script_name"],
)
@click.option(
    "--submit-command",
    help=cli_help["submit_command"],
)
@click.option(
    "--member-ids",
    default="1,2,3,4,5,6,7,8,9,10",
    type=CommaSeparatedInts(),
    help=cli_help["member_ids"],
)
@click.option(
    "--member-type",
    type=str,
    default="",
    help=cli_help["member_type"],
)
@click.option(
    "--parallel/--no-parallel",
    is_flag=True,
    help=cli_help["parallel"],
)
@click.option(
    "--dry/--no-dry",
    is_flag=True,
    help=cli_help["dry"],
)
@click.option(
    "--lhs",
    type=CommaSeparatedStrings(),
    help=cli_help["lhs"],
)
@click.option(
    "--rhs-new",
    type=CommaSeparatedStrings(),
    help=cli_help["rhs_new"],
)
@click.option(
    "--rhs-old",
    type=CommaSeparatedStrings(),
    help=cli_help["rhs_old"],
)
def run_ensemble(
    run_dir,
    perturbed_run_dir,
    run_script_name,
    perturbed_run_script_name,
    experiment_name,
    perturbed_experiment_name,
    submit_command,
    member_ids,
    member_type,
    parallel,
    dry,
    lhs,
    rhs_new,
    rhs_old,
):  # pylint: disable=too-many-positional-arguments
    perturbed_run_dir = perturbed_run_dir if perturbed_run_dir else run_dir
    os.chdir(run_dir)
    job_list = []

    # run the reference
    if not dry:
        logger.info("running unperturbed reference")
        job = submit_command.split() + [run_script_name]
        append_job(job, job_list, parallel)

    # run the ensemble
    for member_id in member_ids:

        Path(perturbed_run_dir.format(member_id=str(member_id))).mkdir(
            exist_ok=True, parents=True
        )
        os.chdir(perturbed_run_dir.format(member_id=str(member_id)))

        runscript = f"{run_dir}/{run_script_name}"

        typed_member_id = prepend_type_to_member_id(member_type, member_id)

        perturbed_run_dir_path = perturbed_run_dir.format(member_id=typed_member_id)
        perturbed_run_script_path = perturbed_run_script_name.format(
            member_id=typed_member_id
        )
        perturbed_runscript = f"{perturbed_run_dir_path}/{perturbed_run_script_path}"

        prepare_perturbed_run_script(
            runscript,
            perturbed_runscript,
            experiment_name,
            perturbed_experiment_name.format(member_id=typed_member_id),
            lhs,
            rhs_new,
            rhs_old,
            get_seed_from_member_id(member_id),
        )

        if not dry:
            job = submit_command.split() + [perturbed_runscript]
            logger.info("running the model with '%s'", " ".join(job))
            append_job(job, job_list, parallel)

    finalize_jobs(job_list, dry, parallel)

    logger.info("model finished!")
