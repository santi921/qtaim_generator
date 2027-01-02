from pathlib import Path
import os, stat, json, time, logging, re
from typing import Optional, Dict, Any, List
import signal
import subprocess
import sys
import threading

import zipfile

from qtaim_gen.source.utils.validation import (
    validation_checks,
    get_val_breakdown_from_folder,
    get_charge_spin_n_atoms_from_folder,
    get_expected_timing_keys,
    qtaim_run_status,
    read_qtaim_out,
    cpprop_integrity,
    qtaim_cpprop_problems,
    qtaim_topology_meta,
    far_heavy_nuclei,
    wfx_nuclei,
    qtaim_poincare_hopf,
    poincare_hopf_needs_exhaustive,
    QTAIM_META_KEY,
    QTAIM_SEARCH_EXHAUSTIVE,
    qtaim_copy_has_all_alpha_defect,
    qtaim_copy_has_mislabeled_cps,
    all_electron_count,
    _FIRST_ECP_Z,
    TIMINGS_PATCHED_KEY,
    _safe_json_load,
    TIMING_PLACEHOLDER,
)

from qtaim_gen.source.utils import provenance
from qtaim_gen.source.utils.io import check_results_exist
from qtaim_gen.source.utils.atomic_write import atomic_json_write
from qtaim_gen.source.core.horton import run_horton_analysis

from qtaim_gen.source.data.engine_versions import ENGINE_VERSION, ROUTINE_ENGINE
from qtaim_gen.source.data.multiwfn import (
    ENGINE_ROUTINES,
    FUKUI_ROUTINES,
    charge_data,
    charge_data_dict,
    bond_order_data,
    bond_order_dict,
    fuzzy_data,
    other_data,
    other_data_dict,
    qtaim_data,
    CHELPG_INPUT_RADII_FILE,
    CHELPG_RADII_FILE,
    chelpg_radii_file,
    MBIS_FAMILY,
    MULTIWFN_MBIS_MAX_Z,
    charge_engine_routines as _engine_routines,
    surface_engine_routines as _surface_engine_routines,
)
from qtaim_gen.source.core.parse_multiwfn import (
    parse_charge_doc,
    parse_charge_base,
    parse_charge_becke,
    parse_charge_doc_adch,
    parse_bond_order_doc,
    parse_bond_order_fuzzy,
    parse_bond_order_ibsi,
    parse_bond_order_laplace,
    parse_fuzzy_doc,
    parse_other_doc,
    parse_other_doc_esp, 
    parse_other_doc_geometry,
    parse_qtaim,
    parse_charge_doc_bader,
    parse_charge_chelpg,
    parse_fuzzy_real_space,
)
from qtaim_gen.source.core.parse_qtaim import (
    QTAIM_CP_FILE, dft_inp_to_dict, get_qtaim_descs, only_atom_cps, qtaim_cp_sidecar,
)

from qtaim_gen.source.utils.io import (
    pull_ecp_dict,
    overwrite_molden_w_ecp,
    check_spin,
    merge_zip_into,
    MULTIWFN_MENU_BANNER,
    MENU_BANNER_REQUIRED_COUNT,
    _PERIODIC_TABLE,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ORDER_OF_OPERATIONS = ["fuzzy_full", "qtaim", "bond", "charge", "other"]
ORDER_OF_OPERATIONS_separate = [
    "fuzzy_full",
    "charge_separate",
    "bond_separate",
    "qtaim",
    "other_separate",  # muting for meta
]


def write_settings_file(folder: str, mem: int = 400000000, n_threads: int = 3) -> None:
    # get loc of qtaim_embed folder
    qtaim_embed_loc = str(Path(__file__).parent.parent.parent)
    old_path = qtaim_embed_loc + "/source/data/settings.ini"
    # copy old path to current path
    # wwrite txt files line by line and add a line n_threads = str(n_threads) + "\n"
    # another line ompstacksize= str(mem) + "\n"
    with open(old_path, "r") as f:
        data = f.read()
    # write to new path
    # remove last line and save separately
    last_lines = data.split("\n")[-3:]
    data = "\n".join(data.split("\n")[:-3])  # remove last line

    new_path = str(Path(folder).joinpath("settings.ini"))
    # if new_path exists remove it
    if os.path.exists(new_path):
        os.remove(new_path)
    with open(new_path, "w") as f:
        f.write(data)
        f.write("  nthreads= {}\n".format(n_threads))
        f.write("  ompstacksize= {}\n".format(mem))
        f.write(last_lines[0] + "\n")  # write last line
        f.write(last_lines[1] + "\n")  # write last line without newline
        f.write(last_lines[2])  # write last line without newline
        f.write("\n")


def write_conversion(
    out_folder: str,
    read_file: str,
    overwrite: bool = False,
    name: str = "convert.in",
    orca_2mkl_cmd: str = "orca_2mkl",
) -> None:
    """
    Function to write a bash script that runs multiwfn on a given input file.
    Args:
        out_folder(str): folder to write the bash script to
        multi_wfn_cmd(str): command to run multiwfn
        multiwfn_input_file(str): input file for multiwfn
        overwrite(bool): whether to overwrite the file if it already exists
        name(str): name of the bash script
    """

    out_file = str(Path.home().joinpath(out_folder, name))
    # print("out_file: {}".format(out_file))

    if not os.path.exists(out_folder):
        os.mkdir(out_folder)

    completed_tf = os.path.exists(out_file) and os.path.getsize(out_file) > 0

    if completed_tf and not overwrite:
        print("file exists and overwrite is true")
        return

    with open(out_file, "w") as f:
        f.write("#!/bin/bash\n")
        # remove .gbw from file name
        read_file = read_file.split(".gbw")[0]
        base = str(Path.home().joinpath(out_folder, read_file))
        convert = "{} '{}' -molden".format(orca_2mkl_cmd, base)
        if os.path.exists(base + ".gbw"):
            # A molden left by a killed run is removed first, before orca_2mkl writes
            # the new one (removing it afterwards deleted the fresh file, so convert
            # failed on every retry). The gbw goes only once orca_2mkl succeeded and
            # wrote a non-empty molden: a failed conversion keeps the only source.
            # Without a gbw, an existing molden is the source and is left alone.
            f.write("rm -f '{}.molden.input'\n".format(base))
            f.write("{0} && [ -s '{1}.molden.input' ] && rm '{1}.gbw'\n".format(convert, base))
        else:
            f.write(convert + "\n")

    st = os.stat(out_file)
    os.chmod(out_file, st.st_mode | stat.S_IEXEC)


def _mfwn_binary(mfwn_file: str) -> Optional[str]:
    """The Multiwfn command a script from write_multiwfn_exe runs (its first word)."""
    import shlex

    try:
        with open(mfwn_file) as f:
            for line in f:
                if " < " in line:
                    return shlex.split(line)[0]
    except (OSError, ValueError, IndexError):
        pass
    return None


def write_multiwfn_exe(
    out_folder: str,
    read_file: str,
    multi_wfn_cmd: str,
    multiwfn_input_file: str,
    convert_gbw: bool = False,
    overwrite: bool = False,
    mv_cpprop: bool = False,
    gbw_override: bool = False,
    name: str = "props.mfwn",
) -> None:
    """
    Function to write a bash script that runs multiwfn on a given input file.
    Args:
        out_folder(str): folder to write the bash script to
        read_file(str): file to read from
        multi_wfn_cmd(str): command to run multiwfn
        multiwfn_input_file(str): input file for multiwfn
        convert_gbw(bool): whether to convert the input file to a gbw file
        mv_cpprop(bool): whether to move the cpprop file to the output folder
        overwrite(bool): whether to overwrite the file if it already exists
        name(str): name of the bash script
        gbw_override(bool): no-op; the wavefunction is always passed relative to
            out_folder (Multiwfn's 200-char input path limit)
    """

    out_file = str(Path.home().joinpath(out_folder, name))
    if not os.path.exists(out_folder):
        os.mkdir(out_folder)

    completed_tf = os.path.exists(out_file) and os.path.getsize(out_file) > 0

    if (not completed_tf) or overwrite:
        with open(out_file, "w") as f:
            f.write("#!/bin/bash\n")
            # Without pipefail the script's exit status is tee's (always 0), so
            # a Multiwfn crash or OOM kill was logged as "Completed" upstream.
            f.write("set -o pipefail\n")
            if convert_gbw:
                f.write("orca_2mkl '" + str(Path.home().joinpath(out_folder)) + "'\n")

            multiwfn_input_file_root = multiwfn_input_file.split("/")[-1].split(".")[0]
            # Relative to out_folder, the script's cwd: Multiwfn 3.8 truncates input
            # paths over 200 chars ("Unable to find the input file", exit 24), and a
            # wavefunction kept only in generator/ must stay reachable
            # (generator/orca.wfx). gbw_override is kept as a no-op.
            bare_file = os.path.relpath(
                str(Path.home().joinpath(out_folder, read_file)), str(Path.home().joinpath(out_folder))
            )

            f.write(
                "{} ".format(multi_wfn_cmd)  # multiwfn command
                + "'" + bare_file + "'"  # wfn/gbw file
                + " < '{}' | tee ".format(multiwfn_input_file)  # multiwfn input file
                + "'" + str(
                    Path.home().joinpath(
                        out_folder, "{}.out".format(multiwfn_input_file_root)
                    )
                ) + "'"  # output file
                + "\n"
            )

            if mv_cpprop:
                f.write(
                    "mv CPprop.txt "
                    + "'" + str(Path.home().joinpath(out_folder, "CPprop.txt")) + "'"
                    + "\n"
                )

        st = os.stat(out_file)
        os.chmod(out_file, st.st_mode | stat.S_IEXEC)


def create_jobs(
    folder: str,
    multiwfn_cmd: str,
    orca_2mkl_cmd: str,
    separate: bool = False,
    debug: bool = True,
    logger: Optional[logging.Logger] = None,
    full_set: int = 0,
    patch_path: bool = False,
    wfx: bool = True,
    exhaustive_qtaim: bool = False,
) -> None:
    """
    Create job files for multiwfn analysis
    Takes:
        folder(str): folder to create jobs in
        multiwfn_cmd(str): command to run multiwfn
        orca_2mkl_cmd(str): command to run orca_2mkl
        separate(bool): whether to separate the analysis into different files
        overwrite(bool): whether to overwrite the output files
        orca_6(bool): whether calc is from orca6
        logger(logging.Logger): logger to log messages
        full_set(int): whether to use full set of analysis (1) or minimal (0)
        patch_path(bool): no-op; Multiwfn is always given the bare wavefunction name
        wfx(bool): whether to use .wfx format instead of .wfn for conversion

    """
    if logger is None:
        logger = logging.getLogger("gbw_analysis")

    if separate:
        routine_list = ORDER_OF_OPERATIONS_separate.copy()
        # routine_list = ["charge_separate"]
    else:
        routine_list = ORDER_OF_OPERATIONS
        # routine_list = ["qtaim", "bond", "charge"]

    if debug:  # just run qtaim in debug mode
        routine_list = ["qtaim"]

    # Determine target wavefunction extension based on --wfx flag
    wf_ext = ".wfx" if wfx else ".wfn"

    # A wavefunction only counts when it carries the canonical name every
    # downstream step opens. Renaming to match the .gbw prefix instead is what
    # produced orca5.wfn files that pass a suffix scan and fail every real
    # read, so the normalization runs the other way now.
    file_read = _normalize_wavefunction_name(folder, logger)
    wf_present = file_read is not None

    bool_gbw = False
    file_gbw = None
    file_molden = None

    file_gbw = _molecule_gbw(folder)
    if file_gbw is not None:
        bool_gbw = True
        file_molden = file_gbw[: -len(".gbw")] + ".molden.input"

    molden_path = os.path.join(folder, "orca.molden.input")
    if not wf_present and bool_gbw:
        # Conversion writes the canonical name whatever the .gbw is called, so
        # a legacy orca5.gbw cannot seed another orca5.wfn.
        file_read = os.path.join(folder, "orca" + wf_ext)
        logger.info(f"file_gbw: {file_gbw}")
        logger.info(f"out folder: {folder}")
        logger.info("wavefunction file not found - writing conversion script")
        try:
            write_conversion(
                out_folder=folder,
                read_file=file_gbw,
                overwrite=True,
                name="convert.in",
                orca_2mkl_cmd=orca_2mkl_cmd,
            )
            routine_list = ["convert"] + routine_list

        except Exception as e:
            logger.error(f"Error writing conversion script: {e}")
    elif not wf_present and os.path.isfile(molden_path) and os.path.getsize(molden_path) > 0:
        # Inputs shipped with orca.molden.input and no gbw: nothing for orca_2mkl to
        # do, so convert.in is a no-op and Multiwfn's convert step reads the molden.
        file_molden = molden_path
        file_read = os.path.join(folder, "orca" + wf_ext)
        logger.info("no gbw in %s - converting %s", folder, molden_path)
        try:
            with open(os.path.join(folder, "convert.in"), "w") as f:
                f.write("#!/bin/bash\n# no gbw: orca.molden.input is the source\n")
            routine_list = ["convert"] + routine_list
        except OSError as e:
            logger.error(f"Error writing conversion script: {e}")

    job_dict = {}

    # print("folder: {}".format(folder))
    for routine in routine_list:
        try:

            if routine == "qtaim":
                job_dict["qtaim"] = os.path.join(folder, "qtaim.txt")
                # write qtaim data file
                with open(os.path.join(folder, "qtaim.txt"), "w") as f:
                    data = qtaim_data(exhaustive=exhaustive_qtaim)
                    f.write(data)

            elif routine == "fuzzy_full":
                # job_dict["fuzzy_full"] = os.path.join(folder, "fuzzy_full.txt")
                # with open(os.path.join(folder, "fuzzy_full.txt"), "w") as f:
                spin_tf = check_spin(folder)
                print("spin_tf: {}".format(spin_tf))
                fuzzy_dict = fuzzy_data(spin=spin_tf, full_set=full_set)
                for key, value in fuzzy_dict.items():
                    job_dict[key] = os.path.join(folder, "{}.txt".format(key))
                    with open(os.path.join(folder, "{}.txt".format(key)), "w") as f:
                        f.write(value)
                    # f.write(data)

            elif routine == "bond":
                job_dict["bond"] = os.path.join(folder, "bond.txt")
                with open(os.path.join(folder, "bond.txt"), "w") as f:
                    data = bond_order_data()
                    f.write(data)

            elif routine == "bond_separate":
                bond_dict = bond_order_dict(full_set=full_set)
                for key, value in bond_dict.items():
                    job_dict[key] = os.path.join(folder, "{}.txt".format(key))
                    with open(os.path.join(folder, "{}.txt".format(key)), "w") as f:
                        f.write(value)

            elif routine == "charge":
                job_dict["charge"] = os.path.join(folder, "charge.txt")
                with open(os.path.join(folder, "charge.txt"), "w") as f:
                    data = charge_data()
                    f.write(data)

            elif routine == "charge_separate":
                charge_dict = charge_data_dict(full_set=full_set)
                for key, value in charge_dict.items():
                    if key == "chelpg":
                        value = _chelpg_input(folder, value, logger)
                    job_dict[key] = os.path.join(folder, "{}.txt".format(key))
                    with open(os.path.join(folder, "{}.txt".format(key)), "w") as f:
                        f.write(value)

            elif routine == "other":
                job_dict["other"] = os.path.join(folder, "other.txt")
                with open(os.path.join(folder, "other.txt"), "w") as f:
                    data = other_data()
                    f.write(data)

            elif routine == "other_separate":
                other_dict = other_data_dict(full_set=full_set)
                for key, value in other_dict.items():
                    job_dict[key] = os.path.join(folder, "{}.txt".format(key))
                    with open(os.path.join(folder, "{}.txt".format(key)), "w") as f:
                        f.write(value)

            elif routine == "convert":
                job_dict["convert"] = os.path.join(folder, "convert.txt")
                with open(os.path.join(folder, "convert.txt"), "w") as f:
                    file_wf_bare = "orca" + wf_ext
                    if wfx:
                        # Multiwfn menu 100 -> 2 -> 4: export to .wfx
                        data = "100\n2\n4\n{}\n0\nq\n".format(file_wf_bare)
                    else:
                        # Multiwfn menu 100 -> 2 -> 5: export to .wfn
                        data = "100\n2\n5\n{}\n0\nq\n".format(file_wf_bare)
                    f.write(data)

            # else:
            #    logger.warning(f"Routine not recognized: {routine}")

        except Exception as e:
            logger.error(f"Error creating job for routine '{routine}': {e}")

    # print(job_dict)
    for key, value in job_dict.items():
        try:
            # if key == "qtaim":
            #    mv_cpprop = True
            # else:
            mv_cpprop = False

            if key == "charge_separate":
                charge_dict = charge_data_dict(full_set=full_set)
                for key, value in charge_dict.items():
                    write_multiwfn_exe(
                        out_folder=folder,
                        read_file=file_read,
                        multi_wfn_cmd=multiwfn_cmd,
                        multiwfn_input_file=value,
                        convert_gbw=False,
                        overwrite=True,
                        name="props_{}.mfwn".format(key),
                        mv_cpprop=mv_cpprop,
                        gbw_override=patch_path,

                    )

            elif key == "bond_separate":
                bond_dict = bond_order_dict(full_set=full_set)
                for key, value in bond_dict.items():
                    write_multiwfn_exe(
                        out_folder=folder,
                        read_file=file_read,
                        multi_wfn_cmd=multiwfn_cmd,
                        multiwfn_input_file=value,
                        convert_gbw=False,
                        overwrite=True,
                        name="props_{}.mfwn".format(key),
                        mv_cpprop=mv_cpprop,
                        gbw_override=patch_path,

                    )

            elif key == "other_separate":
                other_dict = other_data_dict(full_set=full_set)
                for key, value in other_dict.items():
                    write_multiwfn_exe(
                        out_folder=folder,
                        read_file=file_read,
                        multi_wfn_cmd=multiwfn_cmd,
                        multiwfn_input_file=value,
                        convert_gbw=False,
                        overwrite=True,
                        name="props_{}.mfwn".format(key),
                        mv_cpprop=mv_cpprop,
                        gbw_override=patch_path,
                    )
            
            elif key == "convert":
                # use ./ b/c multiwfn throws a fit sometimes
                write_multiwfn_exe(
                    out_folder=folder,
                    gbw_override=True,
                    read_file=file_molden,
                    multi_wfn_cmd=multiwfn_cmd,
                    multiwfn_input_file=value,
                    convert_gbw=False,
                    overwrite=True,
                    name="props_{}.mfwn".format(key),
                    mv_cpprop=mv_cpprop,
                )

            else:
                # print("key: {}".format(key))
                write_multiwfn_exe(
                    out_folder=folder,
                    read_file=file_read,
                    multi_wfn_cmd=multiwfn_cmd,
                    multiwfn_input_file=value,
                    convert_gbw=False,
                    overwrite=True,
                    name="props_{}.mfwn".format(key),
                    mv_cpprop=mv_cpprop,
                    gbw_override=patch_path,
                )

            logger.info(f"Created execution script for {key}")

        except Exception as e:
            logger.error(f"Error creating execution script for {key}: {e}")


NATIVE_CONVERT_MODES = ("fixed", "multiwfn_h")
# <Title> of the orca.wfx core/wavefunction.py writes in each mode; it identifies the
# converter of a wfx on disk (_reject_wavefunction_from_other_converter)
NATIVE_WFX_TITLE = {
    "fixed": "Generated by qtaim_generator (core/wavefunction.py)",
    "multiwfn_h": "Generated by qtaim_generator (core/wavefunction.py, Multiwfn h signs)",
}


def _native_convert(folder: str, mode: str, logger: logging.Logger) -> Optional[str]:
    """The convert step without Multiwfn: the molden orca_2mkl wrote -> orca.wfx with
    core/wavefunction.py. mode "fixed" gives ORCA's h functions their sign on both
    spins; "multiwfn_h" reproduces Multiwfn's alpha-only flip (for parity checks).
    ECP effective charges come from orca.out when present, so ORCA 5 moldens (no
    [Pseudo] block) are read unchanged instead of patched. The wavefunction must
    carry the input's net charge (effective nuclear charges minus electrons), which
    catches an ORCA 5 ECP job whose orca.out is missing. Returns an error message,
    or None on success."""
    from qtaim_gen.source.core.wavefunction import orca5_effective_charges, read_orca_molden, write_wfx

    moldens = sorted(f for f in os.listdir(folder) if f.endswith(".molden.input"))
    if "orca.molden.input" in moldens:
        moldens = ["orca.molden.input"]
    if len(moldens) != 1:
        return f"expected one .molden.input, found {moldens}"
    outs = [f for f in os.listdir(folder) if f.endswith("orca.out") or f.endswith("output.out")]
    zeff = orca5_effective_charges(os.path.join(folder, outs[0])) if outs else None
    wfx = read_orca_molden(os.path.join(folder, moldens[0]), zeff_override=zeff, mwfn_h_compat=mode == "multiwfn_h")
    dft = get_charge_spin_n_atoms_from_folder(folder, logger=logger)
    if dft and dft.get("charge") is not None:
        net = float(wfx["zeff"].sum() - wfx["occ"].sum())
        if abs(net - int(dft["charge"])) > 0.5:
            return (f"wavefunction net charge {net:.1f} but the input has {int(dft['charge'])}: ECP effective "
                    f"charges missing (no [Pseudo] block and {'no' if not outs else 'an incomplete'} orca.out)")
    write_wfx(wfx, os.path.join(folder, "orca.wfx"), title=NATIVE_WFX_TITLE[mode])
    logger.info("native convert (%s): %s -> orca.wfx, %d atoms, %d MOs, %d EDF primitives",
                mode, moldens[0], len(wfx["atnums"]), len(wfx["occ"]), len(wfx["edf_exp"]))
    return None


def run_jobs(
    folder: str,
    separate: bool = False,
    orca_6: bool = True,
    restart: bool = False,
    debug: bool = False,
    logger: Optional[logging.Logger] = None,
    prof_mem: bool = False,
    full_set: int = 0,
    move_results: bool = False,
    clean_jobs_tf: bool = False,
    subprocess_env: Optional[dict] = None,
    check_bcp_count: bool = False,
    bcp_tolerance: int = 2,
    require_qtaim_provenance: bool = False,
    skip_routines: Optional[frozenset] = None,
    recheck_allalpha_qtaim: bool = False,
    recheck_cp_labels: bool = False,
    enforce_poincare_hopf: bool = False,
    native_convert: Optional[str] = None,
) -> None:
    """
    Run conversion and multiwfn jobs
    Takes:
        folder(str): folder to run jobs in
        separate(bool): whether to separate the analysis into different files
        logger(logging.Logger): logger to log messages
        prof_mem(bool): whether to profile memory usage
        full_set(int): whether to use full set of analysis (1) or minimal (0)
        move_results(bool): whether to move results to a separate folder
        clean_jobs_tf(bool): whether to remove job files after running
        skip_routines(frozenset): routines produced elsewhere (the charge
            engine); never sent to Multiwfn
        native_convert(str): None runs Multiwfn's convert step; a mode in
            NATIVE_CONVERT_MODES writes orca.wfx with core/wavefunction.py

    """
    if logger is None:
        logger = logging.getLogger("gbw_analysis")

    spin_tf = check_spin(folder)

    if separate:
        order_of_operations = ORDER_OF_OPERATIONS_separate.copy()
        charge_dict = charge_data_dict(full_set=full_set)
        bond_dict = bond_order_dict(full_set=full_set)
        fuzzy_dict = fuzzy_data(spin=spin_tf, full_set=full_set)
        other_dict = other_data_dict(full_set=full_set)
        [order_of_operations.append(i) for i in charge_dict.keys()]
        [order_of_operations.append(i) for i in bond_dict.keys()]
        [order_of_operations.append(i) for i in fuzzy_dict.keys()]
        [order_of_operations.append(i) for i in other_dict.keys()]

        # Filter phantom keys that have no .mfwn files (used by create_jobs only)
        _phantom_keys = {"charge_separate", "bond_separate", "other_separate", "fuzzy_full"}
        order_of_operations = [o for o in order_of_operations if o not in _phantom_keys]
    else:
        order_of_operations = ORDER_OF_OPERATIONS
        charge_dict = {}
        bond_dict = {}
        fuzzy_dict = {}
        other_dict = {}

    if debug:
        order_of_operations = ["qtaim"]

    # Same canonical-name test as the per-step gate further down, so the two
    # cannot disagree: a legacy orca5.wfn used to pass here and fail there,
    # which skipped conversion and then refused every step.
    wf_present = _wavefunction_present(folder)
    conv_file = None
    for file in os.listdir(folder):
        if file.endswith("convert.in"):
            conv_file = os.path.join(folder, file)

    # run conversion script if wavefunction file is not present
    if not wf_present:
        logger.info("Running conversion script")
        if conv_file is None:
            logger.error("No conversion script (convert.in) found in folder.")
            return

        # run conversion script using subprocess with explicit cwd
        try:
            subprocess.run(["bash", conv_file], cwd=folder, check=True, env=subprocess_env)
        except Exception as e:
            logger.error(f"Error running conversion script: {e}")

        for file in os.listdir(folder):
            if file.endswith(".molden.input"):
                molden_file = os.path.join(folder, file)
            if file.endswith("orca.out") or file.endswith("output.out"):
                orca_out = os.path.join(folder, file)
        if not orca_6 and not native_convert:
            try:
                dict_ecp = pull_ecp_dict(orca_out)
                overwrite_molden_w_ecp(molden_file, dict_ecp)
            except Exception as e:
                logger.error(f"Error replacing ECP values in molden file: {e}")

        order_of_operations = ["convert"] + order_of_operations
        # conversion script should read in .molden file and use multiwfn to convert to .wfn

    # create a json file to store job status

    # Maps each separate-mode operation → (compiled JSON filename, key to check).
    # other.json is built via dict.update() with scalar fields, not keyed by
    # operation name, so each other_* op is checked through one field only it
    # writes (_OTHER_MARKER_KEYS). Checking mere non-emptiness let other_alie
    # be skipped as "data verified" whenever other_geometry had already written
    # its mpp/sdp fields, and the folder then failed on ALIE_Volume forever.
    # In non-separate mode all four dicts are empty so _compiled_map is empty;
    # the {order}.json file check in the loop covers those ops by name.
    _compiled_map: dict = {}
    for _op in charge_dict:
        # charge.json stores {"<op>": {"charge": {...}, "dipole": [...], ...}}
        # so check the nested "charge" sub-key, not just the op-level dict
        _compiled_map[_op] = ("charge.json", _op, "charge")
    for _op in bond_dict:
        _compiled_map[_op] = ("bond.json", _op)
    for _op in fuzzy_dict:
        _compiled_map[_op] = ("fuzzy_full.json", _op)
    for _op in other_dict:
        # KeyError on purpose: an unmapped other_* op would otherwise fall
        # back to the non-emptiness check this map exists to replace
        _compiled_map[_op] = ("other.json", _OTHER_MARKER_KEYS[_op])

    timings = {}
    # On restart, timings may be in generator/ (previous completed run) or
    # job root (interrupted run before move_results_to_folder ran).
    # Check generator/ first, fall back to job root.
    gen_timings = os.path.join(folder, "generator", "timings.json")
    root_timings = os.path.join(folder, "timings.json")
    if os.path.exists(gen_timings):
        timings_read_path = gen_timings
    else:
        timings_read_path = root_timings

    if os.path.exists(timings_read_path):
        if os.path.getsize(timings_read_path) > 0:
            try:
                with open(timings_read_path, "r") as f:
                    timings = json.load(f)
            except json.JSONDecodeError:
                logger.warning(
                    "Corrupted timings.json at %s -- starting fresh",
                    timings_read_path,
                )
                timings = {}

    # Lazy log-scrape cache for backfill_skip_timing -- only the first
    # missing-timing skip pays the parse cost.
    _log_timings_cache: list = []  # 0- or 1-element box for lazy init

    # n_atoms enables length-aware completeness checks in _compiled_data_present.
    # Without it a partial chelpg entry (e.g. 30 of 142 atoms) would be treated
    # as "data verified" and skipped forever while validation keeps failing.
    n_atoms_for_skip: Optional[int] = None
    charge_for_skip: Optional[int] = None
    dft_dict = None
    try:
        from qtaim_gen.source.utils.validation import (
            get_charge_spin_n_atoms_from_folder,
        )
        dft_dict = get_charge_spin_n_atoms_from_folder(folder, logger=logger)
        if dft_dict and dft_dict.get("mol"):
            n_atoms_for_skip = len(dft_dict["mol"])
            if dft_dict.get("charge") is not None and not _has_ecp_atoms(dft_dict):
                charge_for_skip = int(dft_dict["charge"])
    except Exception as e:
        logger.warning(
            "Could not determine n_atoms for skip-completeness check: %s", e
        )
    _fuzzy_routine_set = set(fuzzy_dict.keys()) if separate else set()
    n_electrons_for_skip = all_electron_count(dft_dict) if (recheck_allalpha_qtaim and dft_dict) else None
    mult_for_skip = int(dft_dict["spin"]) if (dft_dict and dft_dict.get("spin") is not None) else None
    atoms_for_skip = ({int(i): a["pos"] for i, a in dft_dict["mol"].items()}
                      if (recheck_cp_labels and dft_dict and dft_dict.get("mol")) else None)

    for order in order_of_operations:
        if skip_routines and order in skip_routines:
            continue
        # Per-sub-job restart: data presence is the primary skip signal; timing
        # is secondary. This handles cases where timings.json was reset/corrupted
        # or a crash occurred between the mfwn script finishing and the timing write.
        if restart:
            # compiled JSON first: a small read that usually settles it before
            # the .out banner scan + parse (and, for qtaim, the CPprop.txt parse)
            step_done = _compiled_data_present(
                folder, order, _compiled_map,
                n_atoms=n_atoms_for_skip,
                fuzzy_routines=_fuzzy_routine_set,
                charge=charge_for_skip,
            ) or _has_usable_step_output(
                folder,
                order,
                n_atoms=n_atoms_for_skip,
                check_bcp_count=check_bcp_count,
                bcp_tolerance=bcp_tolerance,
                require_qtaim_provenance=require_qtaim_provenance,
                charge=charge_for_skip,
                fuzzy_routines=_fuzzy_routine_set,
                recheck_allalpha_qtaim=recheck_allalpha_qtaim,
                recheck_cp_labels=recheck_cp_labels,
                enforce_poincare_hopf=enforce_poincare_hopf,
                n_electrons=n_electrons_for_skip,
                mult=mult_for_skip,
                atoms=atoms_for_skip,
            )
            if step_done:
                has_positive_timing = (
                    order in timings
                    and isinstance(timings[order], (int, float))
                    and timings[order] > 0
                )
                if has_positive_timing:
                    _timing_str = f", timing={timings[order]:.2f}s"
                else:
                    if not _log_timings_cache:
                        _log_timings_cache.append(
                            _parse_timings_from_log(
                                os.path.join(folder, "gbw_analysis.log")
                            )
                        )
                    backfill_skip_timing(timings, order, _log_timings_cache[0], logger)
                    atomic_json_write(
                        os.path.join(folder, "timings.json"), timings
                    )
                    _timing_str = f", timing backfilled={timings[order]:.2f}s"
                logger.info(
                    f"Skipping {order} in {folder}: data verified{_timing_str}"
                )
                continue
            if order in timings and timings[order] > 0:
                logger.warning(
                    f"Timing present for '{order}' in {folder} but output data not found - re-running"
                )

        if prof_mem:
            memory = {}

        mfwn_file = os.path.join(folder, "props_{}.mfwn".format(order))

        # Under --recheck_allalpha_qtaim or --recheck_cp_labels QTAIM never reads an unrestricted .wfn:
        # Multiwfn would read it as all-alpha and overwrite a good record. A rerun for another reason
        # (CP counts, CP labels) needs a .wfx.
        if order == "qtaim" and (recheck_allalpha_qtaim or recheck_cp_labels):
            wf_path = _wavefunction_path(folder)
            if wf_path is not None and wf_path.endswith(".wfn"):
                from qtaim_gen.source.utils.fuzzy_recheck import unrestricted_input

                if (mult_for_skip is not None and mult_for_skip > 1) or unrestricted_input(folder):
                    logger.error(
                        f"refusing to run qtaim from the unrestricted {wf_path}; "
                        f"needs a .wfx (rerun with --wfx after removing the .wfn)")
                    timings[order] = -1
                    # recorded now: steps after this one may all be skipped, and they are what saves
                    atomic_json_write(os.path.join(folder, "timings.json"), timings)
                    continue

        # Precondition: non-convert multiwfn sub-jobs need a wavefunction file.
        # Surfacing it here beats a downstream KeyError in parse_multiwfn.
        if order != "convert" and not _wavefunction_present(folder):
            logger.error(
                f"No orca.wfn or orca.wfx in {folder}; cannot run {order}."
            )
            timings[order] = -1
            continue

        step_name = "native convert" if order == "convert" and native_convert else mfwn_file
        multiwfn_binary = None if order == "convert" and native_convert else _mfwn_binary(mfwn_file)
        logger.info("Running %s", step_name)
        start = time.time()
        step_failure = None
        try:
            if order == "convert" and native_convert:
                step_failure = _native_convert(folder, native_convert, logger)
            else:
                # explicit cwd so the run does not depend on the process CWD
                subprocess.run(["bash", mfwn_file], cwd=folder, check=True, env=subprocess_env)
        except subprocess.CalledProcessError as e:
            step_failure = f"exit status {e.returncode}"
        except Exception as e:
            step_failure = str(e)
        elapsed = time.time() - start

        if clean_jobs_tf and os.path.exists(mfwn_file):
            logger.info(f"Removing file: {mfwn_file}")
            os.remove(mfwn_file)

        if step_failure is None:
            timings[order] = elapsed
            build = provenance.multiwfn_build(os.path.join(folder, f"{order}.out"), multiwfn_binary)
            if order == "convert" and native_convert:
                provenance.record_converter(folder, "native", native_convert)
            elif order == "convert":
                provenance.record_converter(folder, "multiwfn", build=build)
            else:
                provenance.record_routines(folder, [order], "multiwfn", build=build)
            logger.info(f"Completed {order} in {elapsed:.2f} seconds")
        else:
            # A -1 timing fails validate_timing_dict, so the step is redone on
            # the next pass instead of its partial .out being parsed as a result.
            timings[order] = -1
            logger.error(
                f"Failed {order} after {elapsed:.2f} seconds ({step_failure}): {step_name}"
            )

        # save timings to job root - move_results_to_folder() relocates at the end
        try:
            atomic_json_write(os.path.join(folder, "timings.json"), timings)
            logger.info(f"Saved timings.json in {folder}")

            # Heartbeat: touch lock file to keep mtime fresh for stale detection
            _lockfile = os.path.join(folder, ".processing.lock")
            if os.path.exists(_lockfile):
                try:
                    os.utime(_lockfile, None)
                except OSError:
                    pass

            if prof_mem:
                atomic_json_write(os.path.join(folder, "memory.json"), memory)

        except Exception as e:
            logger.error(f"Error saving timings.json: {e}")


def _parse_routine_out(
    routine: str, path: str, fuzzy_routines: Optional[set] = None
) -> Optional[dict]:
    """Parse one Multiwfn `<routine>.out` into the dict parse_multiwfn writes
    to `<routine>.json`. Returns None for a routine with no parser. Raises
    whatever the underlying parser raises, so callers decide what a failure
    means (parse_multiwfn logs it; the restart gate treats it as "rerun").
    """
    fuzzy_routines = fuzzy_routines or set()
    if routine == "fuzzy_full":
        return parse_fuzzy_doc(path)
    if routine in ("fuzzy_bond", "fuzzy"):
        return parse_bond_order_fuzzy(path)
    if routine == "ibsi_bond":
        return parse_bond_order_ibsi(path)
    if routine == "laplacian_bond":
        return parse_bond_order_laplace(path)
    if routine == "other":
        return parse_other_doc(path)
    if routine == "other_esp":
        return parse_other_doc_esp(path, ind_surface_prefix="ESP")
    if routine == "other_alie":
        return parse_other_doc_esp(path, ind_surface_prefix="ALIE")
    if routine == "other_geometry":
        return parse_other_doc_geometry(path)
    if routine == "charge":
        charges, atomic_dipoles, dipole_info = parse_charge_doc(path)
        return {"charge": charges, "dipole": dipole_info, "atomic_dipole": atomic_dipoles}
    if routine in ("hirshfeld", "vdd", "cm5"):
        charges, dipole_info = parse_charge_base(path, corrected=False)
        return {"charge": charges, "dipole": dipole_info}
    if routine == "mbis":
        charges = parse_charge_base(path, corrected=False, dipole=False)
        return {"charge": charges}
    if routine == "bader":
        charges, spin_info = parse_charge_doc_bader(path)
        return {"charge": charges, "spin": spin_info}
    if routine == "adch":
        charges, atomic_dipoles, dipole_info = parse_charge_doc_adch(path)
        return {"charge": charges, "dipole": dipole_info, "atomic_dipole": atomic_dipoles}
    if routine == "becke":
        charges, atomic_dipoles, dipole_info = parse_charge_becke(path)
        return {"charge": charges, "dipole": dipole_info, "atomic_dipole": atomic_dipoles}
    if routine == "chelpg":
        return {"charge": parse_charge_chelpg(path)}
    if routine in fuzzy_routines:
        return parse_fuzzy_real_space(path)
    return None


def parse_multiwfn(
    folder: str,
    separate: bool = False,
    debug: bool = False,
    logger: Optional[logging.Logger] = None,
    full_set: int = 0,
    skip_routines: Optional[frozenset] = None,
) -> None:
    """
    Parse multiwfn output files to jsons and save them in folder
    Takes:
        folder(str): folder to parse
        separate(bool): whether to separate the analysis into different files
        debug(bool): whether to run a minimal set of jobs
        return_dicts(bool): return results as well as writing
        skip_routines(frozenset): routines whose json the charge engine wrote;
            their .out files are not parsed
    """
    # if return_dicts:
    #    compiled_dicts = {}

    if separate:
        routine_list = ORDER_OF_OPERATIONS_separate.copy()
        charge_dict = charge_data_dict(full_set=full_set)
        bond_dict = bond_order_dict(full_set=full_set)
        spin_tf = check_spin(folder)
        # print("spin_tf: {}".format(spin_tf))
        fuzzy_dict = fuzzy_data(spin=spin_tf, full_set=full_set)
        other_dict = other_data_dict(full_set=full_set)
        [routine_list.append(i) for i in charge_dict.keys()]
        [routine_list.append(i) for i in bond_dict.keys()]
        [routine_list.append(i) for i in fuzzy_dict.keys()]
        [routine_list.append(i) for i in other_dict.keys()]
        fuzzy_routines = set(fuzzy_dict.keys())

    else:
        routine_list = ORDER_OF_OPERATIONS
        fuzzy_routines = set()

    if debug:
        routine_list = ["qtaim"]

    for file in os.listdir(folder):
        if file.endswith(".out"):
            file_full_path = os.path.join(folder, file)
            for routine in routine_list:
                # Exact filename match: substring matching double-parsed
                # becke_fuzzy_density.out under both 'becke' and
                # 'becke_fuzzy_density' (same for mbis/*_spin variants),
                # writing wrong-parser output that only list order corrected.
                if file == routine + ".out":
                    # the charge engine wrote this routine's json; a leftover
                    # Multiwfn .out must not overwrite it
                    if skip_routines and routine in skip_routines:
                        continue
                    if routine == "qtaim":
                        # qtaim.out is provenance only; qtaim.json is built
                        # from CPprop.txt below.
                        continue
                    json_file = file_full_path.replace(".out", ".json")
                    try:
                        data = _parse_routine_out(routine, file_full_path, fuzzy_routines)
                    except Exception as e:
                        logger.error(
                            f"Error parsing {routine} in {file_full_path}: {e}"
                        )
                        continue
                    if data is None:
                        logger.warning(
                            f"Unknown routine '{routine}' in file {file_full_path}"
                        )
                        continue
                    atomic_json_write(json_file, data)
                    logger.info(f"Parsed {routine} output to {json_file}")

        elif file == "CPprop.txt" and "qtaim" in routine_list:
            json_file = os.path.join(folder, "qtaim.json")
            cp_prop_path = os.path.join(folder, file)

            # A walltime kill during the CPprop.txt export leaves a partial
            # file; parsing it would replace a complete qtaim.json with a
            # truncated one.
            _qstat = qtaim_run_status(folder)
            if _qstat["have_qtaim_out"] and not _qstat["export_done"]:
                logger.error(
                    f"Skipping qtaim parse in {folder}: qtaim.out shows the "
                    f"CPprop.txt export never completed, so CPprop.txt is partial"
                )
                continue
            # damage qtaim.out cannot show (truncated or spliced after the run)
            try:
                with open(cp_prop_path, "rb") as f:
                    _cpprop_data = f.read()
            except OSError as e:
                logger.error(f"Skipping qtaim parse in {folder}: cannot read CPprop.txt ({e})")
                continue
            _cpprop_problems = cpprop_integrity(_cpprop_data, reported_bcp=_qstat["reported_bcp"])
            if _cpprop_problems:
                logger.error(
                    f"Skipping qtaim parse in {folder}: damaged CPprop.txt "
                    f"({'; '.join(_cpprop_problems)})"
                )
                continue

            inp_loc = None
            inp_orca = None
            for file2 in os.listdir(folder):
                if file2.endswith(".inp"):
                    inp_loc = os.path.join(folder, file2)
                    inp_orca = True

                if file2.endswith("input.in"):
                    inp_loc = os.path.join(folder, file2)
                    inp_orca = False

            try:
                qtaim_dict = parse_qtaim(
                    cprop_file=cp_prop_path, inp_loc=inp_loc, orca_tf=inp_orca
                )
                if qtaim_dict is None or qtaim_dict == {}:
                    logger.error(
                        f"QTAIM parsing returned empty dictionary for {folder}"
                    )
                    continue
                # record-level provenance, last so CP keys keep their order
                meta = qtaim_topology_meta(_cpprop_data, read_qtaim_out(folder))
                meta["far_heavy_nuclei"] = far_heavy_nuclei(_wavefunction_path(folder))
                qtaim_dict[QTAIM_META_KEY] = meta
                (logger.info if meta["poincare_hopf"] == 1 else logger.warning)(
                    f"QTAIM Poincare-Hopf sum {meta['poincare_hopf']} {meta['cp_counts']} "
                    f"({meta['qtaim_search']} search) in {folder}"
                )
                if meta["far_heavy_nuclei"]:
                    logger.warning(
                        "QTAIM: heavy all-electron nuclei far from the origin (Multiwfn may miss "
                        f"their nuclear CP): {meta['far_heavy_nuclei']} in {folder}"
                    )

                atomic_json_write(json_file, qtaim_dict)
                # if return_dicts:
                #    compiled_dicts["qtaim"] = qtaim_dict
                logger.info(f"Parsed qtaim output to {json_file}")
                # the CPs qtaim.json leaves out (rings, cages, NNAs, unpaired BCPs)
                try:
                    sidecar = qtaim_cp_sidecar(cp_prop_path, inp_loc, orca_tf=inp_orca,
                                               engine_meta=meta.get("qtaim_engine"))
                    atomic_json_write(os.path.join(folder, QTAIM_CP_FILE), sidecar)
                    if sidecar["nna"] or sidecar["unpaired_bcp"]:
                        logger.warning(
                            f"QTAIM: {len(sidecar['nna'])} non-nuclear attractor(s) "
                            f"({sum(v['vacuum'] for v in sidecar['nna'].values())} vacuum), "
                            f"{len(sidecar['unpaired_bcp'])} unpaired BCP(s), in {QTAIM_CP_FILE}: {folder}"
                        )
                except Exception as e:
                    logger.error(f"Error writing {QTAIM_CP_FILE}: {e}")

            except Exception as e:
                logger.error(f"Error parsing qtaim: {e}")

    if separate:
        charge_routines = list(charge_dict.keys())
        bond_routines = list(bond_dict.keys())
        # the Fukui routines are charge-engine only: their jsons exist only after an engine run
        fuzzy_routines = list(fuzzy_data(spin=spin_tf, full_set=full_set).keys()) + sorted(FUKUI_ROUTINES)
        other_routines = list(other_dict.keys())
        charge_dict_compiled = {}
        bond_dict_compiled = {}
        fuzzy_dict_compiled = {}
        other_dict_compiled = {}

        # remove double for loops by combining
        directory_files = os.listdir(folder)
        combined_routines = charge_routines + bond_routines + fuzzy_routines + other_routines
        for routine in combined_routines:
            # json name
            file = routine + ".json"
            if file not in directory_files:
                continue
            if routine != file.split(".json")[0]:
                continue
            full_path = os.path.join(folder, file)
            # Zero-byte or malformed intermediate (e.g. multiwfn crashed
            # between opening the json and writing content) must not kill
            # the compile loop -- the routine is just treated as missing.
            try:
                if os.path.getsize(full_path) == 0:
                    logger.warning("Skipping empty intermediate %s", full_path)
                    continue
                with open(full_path, "r") as f:
                    payload = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                logger.warning("Skipping unreadable intermediate %s: %s", full_path, e)
                continue
            if routine in charge_routines:
                charge_dict_compiled[routine] = payload
            elif routine in bond_routines:
                bond_dict_compiled[routine] = payload
            elif routine in fuzzy_routines:
                try:
                    fuzzy_dict_compiled[routine] = payload[routine]
                except (KeyError, TypeError) as e:
                    logger.warning(
                        "Fuzzy intermediate %s missing top-level '%s' key: %s",
                        full_path, routine, e,
                    )
                    continue
            elif routine in other_routines:
                if isinstance(payload, dict):
                    other_dict_compiled.update(payload)
                            
                    # remove the file
                    # if os.path.exists(os.path.join(folder, file)):
                    #    logger.info(f"Removing file: {file}")
                    #    os.remove(os.path.join(folder, file))

        if charge_dict_compiled:
            atomic_json_write(os.path.join(folder, "charge.json"), charge_dict_compiled)
            # if return_dicts:
            #    compiled_dicts["charge"] = charge_dict_compiled
            logger.info("Compiled charge.json")

        if bond_dict_compiled:
            atomic_json_write(os.path.join(folder, "bond.json"), bond_dict_compiled)
            # if return_dicts:
            #    compiled_dicts["bond"] = bond_dict_compiled
            logger.info("Compiled bond.json")

        if fuzzy_dict_compiled:
            atomic_json_write(os.path.join(folder, "fuzzy_full.json"), fuzzy_dict_compiled)
            # if return_dicts:
            #    compiled_dicts["fuzzy_full"] = fuzzy_dict_compiled
            logger.info("Compiled fuzzy_full.json")

        if other_dict_compiled:
            atomic_json_write(os.path.join(folder, "other.json"), other_dict_compiled)
            # if return_dicts:
            #    compiled_dicts["other"] = other_dict_compiled
            logger.info("Compiled other.json")

    # clean individual json files if separate AFTER compiled jsons writtent to ensure
    # data isn't lost if error occurs
    if separate:
        for routine in combined_routines:
            file = routine + ".json"
            if file in directory_files:
                os.remove(os.path.join(folder, file))
                logger.info(f"Removed {file}")


def clean_jobs(
    folder: str,
    separate: bool = False,
    logger: Optional[logging.Logger] = None,
    full_set: int = 0,
    move_results: bool = True,
) -> None:
    """
    Clean up the mess of files created by the analysis
    Takes:
        folder(str): folder to clean
        separate(bool): whether to separate the analysis into different files
        logger(logging.Logger): logger to log messages
    Removes:
        - all .mfwn files
        - all .txt files that are not in the order of operations
        - all .out files that are not in the order of operations
        - all molden.input files
        - all convert.in files
    """
    if logger is None:
        logger = logging.getLogger("gbw_analysis")
    logger.info("Cleaning up jobs in folder: {}".format(folder))

    if separate:
        order_of_operations = ORDER_OF_OPERATIONS_separate.copy()
        charge_dict = charge_data_dict(full_set=full_set)
        [order_of_operations.append(i) for i in charge_dict.keys()]
        bond_dict = bond_order_dict(full_set=full_set)
        [order_of_operations.append(i) for i in bond_dict.keys()]
        spin_tf = check_spin(folder)
        fuzzy_dict = fuzzy_data(spin=spin_tf, full_set=full_set)
        other_dict = other_data_dict(full_set=full_set)
        [order_of_operations.append(i) for i in fuzzy_dict.keys()]
        [order_of_operations.append(i) for i in other_dict.keys()]
    else:
        order_of_operations = ORDER_OF_OPERATIONS

    txt_files = []
    txt_files = [i + ".txt" for i in order_of_operations] + ["convert.txt"]
    txt_files += [i + ".out" for i in order_of_operations] + ["convert.out"]
    txt_files += [i for i in ["settings.ini", "convert.out", "convert.txt"]]
    zip_file_out = os.path.join(folder, "out_files.zip")
    # print all jobs ending in .mfwn
    for file in os.listdir(folder):
        try:
            if file.endswith(".mfwn"):
                os.remove(os.path.join(folder, file))
                logger.info(f"Removed {file}")
            if file.endswith(".txt"):
                if file in txt_files:
                    os.remove(os.path.join(folder, file))
                    logger.info(f"Removed {file}")                   
            if file.endswith(".molden.input"):
                os.remove(os.path.join(folder, file))
                logger.info(f"Removed {file}")
            if file.endswith("settings.ini"):
                os.remove(os.path.join(folder, file))
                logger.info(f"Removed {file}")
            if file.endswith("convert.in"):
                os.remove(os.path.join(folder, file))
                logger.info(f"Removed {file}")
            # NOT CPprop.txt: it is collected into out_files.zip below and
            # deleted only after the zip is safely merged. Deleting it here made
            # the zip's CPprop.txt clause dead code, which is why no archived
            # job retained the one file needed to diagnose a lost critical
            # point (the per-CP property blocks live nowhere else -- qtaim.out
            # carries only the count).
            if file.endswith("fuzzy_full.txt"):
                os.remove(os.path.join(folder, file))
                logger.info(f"Removed {file}")
            if file.endswith((".wfn", ".wfx")):
                # if there is a gbw in the folder remove wfn/wfx
                if any(f.endswith(".gbw") for f in os.listdir(folder)):
                    os.remove(os.path.join(folder, file))
                    logger.info(f"Removed {file}")

        except Exception as e:
            logger.info(f"Couldn't rm file {file}: {e}")

    # unrestricted .wfn set aside by --recheck_allalpha_qtaim; only reached after validation passed
    for base in (folder, os.path.join(folder, "generator")):
        if os.path.isdir(base):
            for file in os.listdir(base):
                if file.endswith(".wfn" + ALLALPHA_WFN_SUFFIX):
                    try:
                        os.remove(os.path.join(base, file))
                        logger.info(f"Removed {file}")
                    except OSError as e:
                        logger.info(f"Couldn't rm file {file}: {e}")

    # zip all out files - collect first, delete only after zip is safely merged
    files_to_zip = [
        f for f in os.listdir(folder)
        if (f.endswith(".out") and f != "orca.out") or f.endswith("CPprop.txt")
    ]
    successfully_zipped = []
    cpprop_problems = []
    if "CPprop.txt" in files_to_zip:
        try:
            with open(os.path.join(folder, "CPprop.txt"), "rb") as f:
                cpprop_problems = cpprop_integrity(f.read(), reported_bcp=qtaim_run_status(folder)["reported_bcp"])
        except OSError as e:
            cpprop_problems = [f"unreadable: {e}"]
    if cpprop_problems:
        logger.error(f"Archiving damaged CPprop.txt in {folder} as CPprop.corrupt.txt "
                     f"(with its qtaim.out as qtaim.corrupt.out): {'; '.join(cpprop_problems)}")
    with zipfile.ZipFile(zip_file_out, "w") as zipf:
        for file in files_to_zip:
            try:
                arcname = file
                # kept as evidence under names that cannot replace the sound
                # CPprop.txt and its own qtaim.out in generator/out_files.zip,
                # which would leave the archive pairing two different runs
                if cpprop_problems and file == "CPprop.txt":
                    arcname = "CPprop.corrupt.txt"
                elif cpprop_problems and file == "qtaim.out":
                    arcname = "qtaim.corrupt.out"
                zipf.write(os.path.join(folder, file), arcname=arcname)
                successfully_zipped.append(file)
                logger.info(f"Zipped {file}")
            except Exception as e:
                logger.info(f"Couldn't zip {file}: {e}")

    if move_results:
        results_folder = os.path.join(folder, "generator")
        merge_zip_into(
            zip_file_out,
            os.path.join(results_folder, "out_files.zip"),
            logger=logger,
        )

    # delete only files that were successfully written to the zip
    for file in successfully_zipped:
        fp = os.path.join(folder, file)
        if os.path.exists(fp):
            try:
                os.remove(fp)
                logger.info(f"Removed {file} after zip")
            except Exception as e:
                logger.info(f"Couldn't remove {file}: {e}")


# Matches `Completed <key> in <s> seconds` lines emitted by
# qtaim_gen.source.core.omol.gbw_analysis (see logger.info call there).
_TIMING_LOG_PATTERN = re.compile(
    r"Completed\s+(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s+in\s+(?P<seconds>[-+]?\d*\.?\d+)\s+seconds"
)


def _parse_timings_from_log(log_path: str) -> dict:
    """Extract `Completed <key> in <seconds> seconds` entries from a log file.

    Returns a dict {key: seconds_float}. Last-occurrence wins (most recent run).
    Missing/unreadable log returns {}.
    """
    results: dict = {}
    if not os.path.isfile(log_path):
        return results
    try:
        with open(log_path, "r") as f:
            for line in f:
                m = _TIMING_LOG_PATTERN.search(line)
                if m:
                    try:
                        results[m.group("key")] = float(m.group("seconds"))
                    except ValueError:
                        continue
    except OSError:
        return {}
    return results


def backfill_skip_timing(
    timings: dict,
    order: str,
    log_timings: dict,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Stamp a backfilled timing entry for a restart-skipped routine.

    Used when the routine's data files exist on disk but its timing key is
    absent from timings.json -- without this, the next validate_timing_dict
    call fails on the missing key and the folder loops on HPC.

    Strategy:
      1. If `log_timings[order] > 0`, use that scraped value.
      2. Otherwise stamp TIMING_PLACEHOLDER.
    In both cases, record provenance under TIMINGS_PATCHED_KEY so the
    validator accepts the sentinel and downstream aggregates can filter it.
    Mutates *timings* in place. Caller is responsible for persisting.
    """
    log_val = log_timings.get(order)
    if isinstance(log_val, (int, float)) and log_val > 0:
        timings[order] = log_val
        source, value = "log", log_val
    else:
        timings[order] = TIMING_PLACEHOLDER
        source, value = "placeholder", TIMING_PLACEHOLDER
    marker = timings.get(TIMINGS_PATCHED_KEY)
    if not isinstance(marker, dict):
        marker = {}
    marker[order] = {"source": source, "value": value}
    timings[TIMINGS_PATCHED_KEY] = marker
    if logger:
        logger.info(
            "Backfilled missing timing for '%s' = %.2f (%s)", order, value, source,
        )


def patch_timings_from_log(
    folder: str,
    full_set: int = 0,
    spin_tf: bool = False,
    move_results: bool = True,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Fill missing keys in timings.json by recovering values from gbw_analysis.log.

    Strategy:
      1. Load existing timings from generator/timings.json (if move_results) or
         folder/timings.json.
      2. Parse `Completed <key> in <s> seconds` lines from gbw_analysis.log.
      3. For each expected key for the given full_set/spin_tf, if missing from
         timings dict, fill with log value if found, otherwise -1.0 sentinel.
         Validation accepts -1.0 only for keys listed in `_timings_patched`,
         so synthetic timings remain loudly flagged in downstream aggregates.
      4. Stamp a `_timings_patched` provenance marker listing patched keys and
         their source (log vs placeholder) so downstream consumers can filter
         out synthetic timings from aggregates.
      5. Atomic-write back to the same file.

    Returns True if any key was patched, False otherwise (including when file
    does not exist).
    """
    if move_results:
        timings_path = os.path.join(folder, "generator", "timings.json")
    else:
        timings_path = os.path.join(folder, "timings.json")

    if not os.path.isfile(timings_path):
        if logger:
            logger.warning("patch_timings: %s not found, skipping", timings_path)
        return False

    try:
        with open(timings_path, "r") as f:
            timings = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        if logger:
            logger.warning("patch_timings: cannot read %s: %s", timings_path, e)
        return False

    log_path = os.path.join(folder, "gbw_analysis.log")
    log_timings = _parse_timings_from_log(log_path)

    expected, _ = get_expected_timing_keys(full_set=full_set, spin_tf=spin_tf)
    # as validate_timing_dict: routines that are current engine output (provenance.json) and
    # permanently skipped routines have no step timing, so they get no placeholder; a
    # surface_engine timing stands in for 'other'
    prov = provenance.load(folder)
    expected = [k for k in expected if k not in provenance.engine_routines(prov) | provenance.skipped(prov)]
    surface_done = isinstance(timings.get("surface_engine"), (int, float)) and timings["surface_engine"] > 0
    patched: dict = {}
    for key in expected:
        if key == "other" and surface_done:
            continue
        # validate_timing_dict accepts 'other' or 'other_alie'; if asked for
        # 'other' but only 'other_alie' is present (or vice versa), don't patch
        if key == "other" and ("other" in timings or "other_alie" in timings):
            continue
        existing = timings.get(key)
        if isinstance(existing, (int, float)) and existing > 0:
            continue
        # 'other' is the canonical expected name; record it under 'other_alie'
        # since that's the actual key written by the analysis pipeline
        write_key = "other_alie" if key == "other" else key
        if key in log_timings and log_timings[key] > 0:
            timings[write_key] = log_timings[key]
            patched[write_key] = {"source": "log", "value": log_timings[key]}
        else:
            timings[write_key] = TIMING_PLACEHOLDER
            patched[write_key] = {"source": "placeholder", "value": TIMING_PLACEHOLDER}

    if not patched:
        if logger:
            logger.info("patch_timings: nothing to patch in %s", timings_path)
        return False

    # Provenance marker so W&B / tracking_db / aggregates can filter synthetic timings
    existing_marker = timings.get(TIMINGS_PATCHED_KEY) or {}
    if not isinstance(existing_marker, dict):
        existing_marker = {}
    existing_marker.update(patched)
    timings[TIMINGS_PATCHED_KEY] = existing_marker

    atomic_json_write(timings_path, timings)
    if logger:
        for key, info in patched.items():
            logger.info(
                "patch_timings: %s = %.2f (%s)", key, info["value"], info["source"]
            )
        logger.info(
            "patch_timings: wrote %d patched key(s) to %s", len(patched), timings_path
        )
    return True



def setup_logger(folder: str, name: str = "gbw_analysis") -> logging.Logger:
    logger = logging.getLogger(f"{name}-{folder}")
    # Avoid duplicate handlers
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fh = logging.FileHandler(os.path.join(folder, "gbw_analysis.log"))
        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def move_results_to_folder(
    folder: str, logger: logging.Logger, clean: bool = True
) -> None:
    """
    Docstring for move_results_to_folder

    :param folder: Description
    :type folder: str
    :param logger: Description
    :type logger: logging.Logger
    :param clean: Description
    :type clean: bool
    """
    results_list = [
        "timings.json",
        "charge.json",
        "bond.json",
        "fuzzy_full.json",
        "qtaim.json",
        QTAIM_CP_FILE,
        "other.json",
        "orca.json",
        "horton.json",
        provenance.PROVENANCE_FILE,
        DDEC6_JSON,
    ]
    results_folder = os.path.join(folder, "generator")

    os.makedirs(results_folder, exist_ok=True)

    for file in os.listdir(folder):
        if file in results_list:
            # if file exists in results folder, merge the jsons
            existing_path = os.path.join(results_folder, file)
            new_path = os.path.join(folder, file)
            if os.path.exists(existing_path):
                try:
                    if file in ("qtaim.json", QTAIM_CP_FILE):
                        # A root qtaim.json (or its sidecar) is only this run's result when the CPprop.txt it
                        # was parsed from is newer than the generator/ record and intact.
                        # Otherwise it is a leftover (clean=False keeps the root copy and
                        # CPprop.txt, and every pass re-parses them; parse_multiwfn refuses a
                        # damaged CPprop.txt and leaves the old root copy in place) and must
                        # not undo a later rerun or patch.
                        cpprop = os.path.join(folder, "CPprop.txt")
                        if not (os.path.isfile(cpprop)
                                and os.path.getmtime(cpprop) > os.path.getmtime(existing_path)
                                and not qtaim_cpprop_problems(folder, root_only=True)):
                            logger.warning(
                                "Kept generator/qtaim.json in %s: root qtaim.json is not from an "
                                "intact CPprop.txt newer than it", folder,
                            )
                            if clean:
                                os.remove(new_path)
                            continue
                    with open(new_path, "r") as f:
                        data_new = json.load(f)
                    try:
                        with open(existing_path, "r") as f:
                            data_existing = json.load(f)
                    except (json.JSONDecodeError, OSError) as e:
                        # Quarantine corrupted destination so the fresh data
                        # can overwrite it. Without this, a malformed
                        # generator/<file>.json (e.g. trailing-comma
                        # charge.json from a pre-atomic-write era) is
                        # immortal: the merge keeps failing and the fresh
                        # data is silently dropped, so validation never recovers.
                        corrupt_path = existing_path + ".corrupt"
                        try:
                            os.replace(existing_path, corrupt_path)
                            logger.error(
                                "Quarantined unreadable %s -> %s (%s); "
                                "fresh data will overwrite",
                                existing_path, corrupt_path, e,
                            )
                        except OSError as mv_err:
                            logger.error(
                                "Failed to quarantine %s: %s",
                                existing_path, mv_err,
                            )
                        data_existing = {}
                    # qtaim.json is keyed by critical point, not by step: a fresh root copy
                    # is the full CP set of this run's CPprop.txt, and merging it would keep
                    # CPs (or mislabeled atom pairs) that only the old record had
                    if file in ("qtaim.json", QTAIM_CP_FILE) and isinstance(data_new, dict) and data_new:
                        data_merged = data_new
                        action = "Replaced"
                    elif file == provenance.PROVENANCE_FILE:
                        # entry by entry, so a routine this run did not touch keeps its record
                        data_merged = provenance.merge(data_existing, data_new)
                        action = "Merged"
                    elif isinstance(data_existing, dict) and isinstance(data_new, dict):
                        data_merged = {**data_existing, **data_new}
                        action = "Merged"
                    else:
                        data_merged = data_new  # if not dict, just overwrite
                        action = "Replaced"
                    atomic_json_write(existing_path, data_merged)

                    logger.info(f"{action} {file} into results folder")
                    # remove the original file

                    if clean:
                        os.remove(new_path)
                except Exception as e:
                    logger.error(f"Error moving {file} into results folder: {e}")
            else:
                try:
                    os.rename(
                        os.path.join(folder, file),
                        os.path.join(results_folder, file),
                    )
                    logger.info(f"Moved {file} to results folder")
                except Exception as e:
                    logger.error(f"Error moving file {file}: {e}")


def _validate_parse_completeness(orca_dict: dict) -> bool:
    """Thin wrapper - canonical implementation lives in parse_orca."""
    from qtaim_gen.source.core.parse_orca import validate_parse_completeness
    return validate_parse_completeness(orca_dict)


def _extract_orca_out_from_archive(folder: str, logger: logging.Logger) -> bool:
    """Try to extract just orca.out from orca.tar.zst in *folder*.

    Tries `tar --zstd` first; on hosts whose tar lacks zstd support
    (e.g. some HPC login nodes), falls back to two-step
    `unzstd -k` + `tar -xf`. Leaves orca.tar.zst in place on success.

    Returns True if orca.out was successfully extracted.
    """
    tar_zst = os.path.join(folder, "orca.tar.zst")
    if not os.path.isfile(tar_zst):
        return False

    out_path = os.path.join(folder, "orca.out")

    try:
        subprocess.run(
            ["tar", "--zstd", "-xf", "orca.tar.zst", "orca.out"],
            cwd=folder,
            check=True,
            capture_output=True,
        )
        if os.path.isfile(out_path):
            logger.info("Extracted orca.out from orca.tar.zst")
            return True
        # tar exited 0 but orca.out is not on disk: member missing from archive,
        # not a tar capability problem. Don't try the fallback.
        logger.warning(
            "tar --zstd succeeded but orca.out not present in %s",
            tar_zst,
        )
        return False
    except FileNotFoundError as e:
        logger.warning("tar not available: %s", e)
        return False
    except subprocess.CalledProcessError as e:
        stderr_snip = (e.stderr or b"").decode(errors="replace")[:500]
        logger.info(
            "tar --zstd failed (exit %s): %s; falling back to unzstd+tar",
            e.returncode,
            stderr_snip.strip(),
        )

    tar_path = os.path.join(folder, "orca.tar")
    if os.path.isfile(tar_path):
        # Pre-existing orca.tar would be silently clobbered by `unzstd -k -f`.
        # Refuse rather than risk overwriting unrelated user data.
        logger.warning(
            "Refusing fallback: %s already exists; not overwriting", tar_path
        )
        return False

    created_tar = False
    try:
        subprocess.run(
            ["unzstd", "-k", "-f", "orca.tar.zst"],
            cwd=folder,
            check=True,
            capture_output=True,
        )
        created_tar = os.path.isfile(tar_path)
        subprocess.run(
            ["tar", "-xf", "orca.tar", "orca.out"],
            cwd=folder,
            check=True,
            capture_output=True,
        )
        extracted = os.path.isfile(out_path)
        if extracted:
            logger.info("Extracted orca.out via unzstd+tar fallback")
        return extracted
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        stderr_snip = ""
        if isinstance(e, subprocess.CalledProcessError):
            stderr_snip = (e.stderr or b"").decode(errors="replace")[:500].strip()
        logger.warning(
            "Could not extract orca.out from archive (fallback failed): %s %s",
            e,
            stderr_snip,
        )
        return False
    finally:
        if created_tar and os.path.isfile(tar_path):
            try:
                os.remove(tar_path)
            except OSError as e:
                logger.warning("Could not remove intermediate orca.tar: %s", e)


def _engine_outputs_present(folder: str, spin_tf: bool, full_set: int = 0) -> bool:
    """True when generator/ holds a completed charge-engine run: a positive
    charge_engine timing, every wanted routine current engine output in
    provenance.json (not Multiwfn's, not from a version that left it out or changed
    it since), and every engine routine in the compiled jsons."""
    gen = os.path.join(folder, "generator")
    file_of = {
        "hirshfeld": "charge.json", "adch": "charge.json", "cm5": "charge.json",
        "becke": "charge.json", "vdd": "charge.json", "mbis": "charge.json", "chelpg": "charge.json",
        "fuzzy_bond": "bond.json", "ibsi_bond": "bond.json", "laplacian_bond": "bond.json",
    }
    try:
        with open(os.path.join(gen, "timings.json")) as f:
            timings = json.load(f)
        if not timings.get("charge_engine", 0) > 0:
            return False
        prov = provenance.load(folder)
        wanted = _engine_routines(full_set, spin_tf) - provenance.skipped(prov)
        if not wanted <= provenance.engine_routines(prov):
            return False
        want = {}
        for routine in wanted:
            want.setdefault(file_of.get(routine, "fuzzy_full.json"), []).append(routine)
        for name, keys in want.items():
            with open(os.path.join(gen, name)) as f:
                data = json.load(f)
            # IBSI and LBO may have no pair to report (no pair within 3.5 Angstrom; no LBO above
            # the threshold), so an empty entry of theirs is complete; an empty fuzzy_bond is not
            if not all(isinstance(data.get(k), dict) if k in ("ibsi_bond", "laplacian_bond") else data.get(k)
                       for k in keys):
                return False
    except (OSError, json.JSONDecodeError, TypeError):
        return False
    return True


def _record_skipped(folder: str, records: dict, logger: logging.Logger) -> None:
    """Record {routine: {"reason", "by"}} as permanently skipped in provenance.json."""
    provenance.record_skips(folder, records)
    logger.info("recorded permanently skipped routines in %s: %s", folder, records)


def _multiwfn_permanent_skips(folder: str, full_set: int) -> dict:
    """Routines Multiwfn can never compute for the folder's molecule: the MBIS family
    beyond MULTIWFN_MBIS_MAX_Z at full_set >= 1."""
    if full_set < 1:
        return {}
    atnums = _input_atomic_numbers(folder)
    if not atnums or max(atnums) <= MULTIWFN_MBIS_MAX_Z:
        return {}
    return {r: {"reason": f"z_above_{MULTIWFN_MBIS_MAX_Z}", "by": "multiwfn"} for r in MBIS_FAMILY}


def _skip_routines(folder: str, full_set: int, charge_engine: bool) -> Optional[frozenset]:
    """Routines never sent to Multiwfn: the engine's, or those Multiwfn cannot do."""
    if charge_engine:
        return ENGINE_ROUTINES
    skips = _multiwfn_permanent_skips(folder, full_set)
    return frozenset(skips) if skips else None


def _update_timing(folder: str, key: str, seconds: float, logger: logging.Logger) -> None:
    timings_path = os.path.join(folder, "timings.json")
    timings = {}
    if os.path.isfile(timings_path) and os.path.getsize(timings_path) > 0:
        try:
            with open(timings_path) as f:
                timings = json.load(f)
        except json.JSONDecodeError:
            logger.warning("%s: unreadable %s, rewriting", key, timings_path)
    timings[key] = seconds
    atomic_json_write(timings_path, timings)


def _drop_engine_records(folder: str, timing_keys, routines) -> None:
    """Remove engine timings (root and generator/ timings.json) and the routines' provenance
    entries before an engine rewrites its outputs. The engine writes them again when it
    succeeds; if its process dies first (killed for memory in a worker that runs the engines
    in process), records of an earlier run would otherwise vouch for half-written outputs.
    Permanent skips are kept."""
    for timings_path in (os.path.join(folder, "timings.json"), os.path.join(folder, "generator", "timings.json")):
        t = _safe_json_load(timings_path)
        if isinstance(t, dict) and any(k in t for k in timing_keys):
            for k in timing_keys:
                t.pop(k, None)
            atomic_json_write(timings_path, t)
    provenance.drop(folder, set(routines) - provenance.skipped(provenance.load(folder)))


def _run_charge_engine(
    folder: str,
    n_threads: int,
    logger: logging.Logger,
    restart: bool = False,
    full_set: int = 0,
) -> bool:
    """Compute the charge-engine routines with core/charge_engine.py and write
    each as the per-step <routine>.json parse_multiwfn would have produced from
    Multiwfn, plus a 'charge_engine' timing. parse_multiwfn then compiles them
    into charge.json / bond.json / fuzzy_full.json unchanged."""
    spin_tf = check_spin(folder)
    if restart and _engine_outputs_present(folder, spin_tf, full_set):
        logger.info("charge_engine: completed run found in generator/ - skipping")
        return True

    wf_path = _wavefunction_path(folder)
    if wf_path is None or not wf_path.endswith(".wfx"):
        logger.error("charge_engine: needs orca.wfx, found %s", wf_path)
        return False

    import numba
    from qtaim_gen.source.core import charge_engine

    _drop_engine_records(folder, ["charge_engine"], _engine_routines(full_set, spin_tf))
    # the Fukui functions need the unoccupied orbitals, which only the molden of the convert
    # step has (clean_jobs removes it); without one they are recorded as skipped (no_molden)
    moldens = sorted(f for f in os.listdir(folder) if f.endswith(".molden.input"))
    if "orca.molden.input" in moldens:
        moldens = ["orca.molden.input"]
    molden_path = os.path.join(folder, moldens[0]) if len(moldens) == 1 else None
    if len(moldens) > 1:
        logger.error("charge_engine: %d moldens and none named orca.molden.input in %s: %s; the Fukui "
                     "functions are not computed and the run is not counted as done", len(moldens), folder, moldens)

    numba.set_num_threads(max(1, min(n_threads, numba.config.NUMBA_NUM_THREADS)))
    start = time.time()
    try:
        out = charge_engine.run(wf_path, full_set=full_set, molden_path=molden_path, load=_load_wfx,
                                load_shared=_wfx_cached(wf_path))
    except Exception as e:
        logger.error("charge_engine failed on %s: %s", wf_path, e)
        return False
    elapsed = time.time() - start

    meta = out.get("_meta", {})
    wanted = _engine_routines(full_set, spin_tf)
    # an engine skip is permanent for this wavefunction: record it so validation stops expecting
    # those routines, instead of the folder rerunning the engine on every pass. Not so for what
    # depends on the folder's files rather than the wavefunction: a molden that does not match the
    # wfx, or several moldens to choose from; those routines stay missing, the run fails and reruns
    transient = {"molden_mismatch"} | ({"no_molden"} if len(moldens) > 1 else set())
    permanent = {r: {"reason": entry["reason"], "by": "charge_engine"}
                 for entry in meta.get("skipped", []) if entry["reason"] not in transient
                 for r in entry.get("routines", ()) if r in wanted}
    if meta.get("skipped"):
        logger.warning("charge_engine skipped schemes in %s: %s", folder, meta["skipped"])
    if permanent:
        _record_skipped(folder, permanent, logger)
    wanted = wanted - set(permanent)
    written = []
    for routine in sorted(wanted):
        if routine not in out:
            logger.error("charge_engine produced no %s for %s", routine, folder)
            continue
        atomic_json_write(os.path.join(folder, f"{routine}.json"), out[routine])
        written.append(routine)

    if len(written) != len(wanted):
        # no charge_engine timing and no provenance for a partial run: validation then
        # fails and the engine reruns, instead of a missing routine keeping an older (e.g.
        # Multiwfn) value under a record that says the engine produced it. Records of an
        # earlier complete run go too: move_results merges both files, so they would
        # otherwise survive this run.
        logger.error("charge_engine: wrote %d of %d routines in %s; removing the charge_engine timing",
                     len(written), len(wanted), folder)
        for timings_path in (os.path.join(folder, "timings.json"), os.path.join(folder, "generator", "timings.json")):
            try:
                with open(timings_path) as f:
                    timings = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(timings, dict) and timings.pop("charge_engine", None) is not None:
                atomic_json_write(timings_path, timings)
        provenance.drop(folder, wanted)
        return False
    _update_timing(folder, "charge_engine", elapsed, logger)
    spec = {"grid": meta.get("grid")}
    fukui_spec = {k: (meta.get("fukui") or {}).get(k) for k in ("delta", "degeneracy_tol")}
    for family, extra in ((set(written) - set(MBIS_FAMILY) - FUKUI_ROUTINES, {}),
                          (set(written) & set(MBIS_FAMILY), {"mbis_mode": meta.get("mbis_mode")}),
                          (set(written) & FUKUI_ROUTINES, {"fukui": fukui_spec})):
        if family:
            provenance.record_routines(folder, sorted(family), "charge_engine", ENGINE_VERSION, spec={**spec, **extra})
    provenance.record_engine(folder, "charge_engine", meta)
    logger.info(
        "charge_engine: %d routines in %.2f s (nelec grid %.4f of %.1f)",
        len(written), elapsed, meta.get("nelec_grid_becke", float("nan")),
        meta.get("nelec_wfx", float("nan")),
    )
    return True


DDEC6_JSON = "ddec6.json"


def _ddec6_result_path(folder: str) -> Optional[str]:
    """Path of a ddec6.json holding a ddec6 charge entry, root first; None when absent."""
    for base in (folder, os.path.join(folder, "generator")):
        path = os.path.join(base, DDEC6_JSON)
        try:
            with open(path) as f:
                if json.load(f).get("ddec6", {}).get("charge"):
                    return path
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
    return None


def _run_ddec6(folder: str, n_threads: int, logger: logging.Logger, restart: bool = False) -> bool:
    """DDEC6 (core/ddec6.py, a port of Chargemol) on orca.wfx. Writes ddec6.json (the
    charge.json entry, the fuzzy_full.json features, the bond.json entries and _meta), a
    'ddec6' timing, a
    provenance entry and the run's _meta as the provenance engine record; _merge_ddec6
    merges it after parse_multiwfn. On a restart a result that is current engine output
    is kept. Molecules above ddec6.MAX_ATOMS atoms, and wavefunctions on which Chargemol
    stops, are recorded as permanently skipped."""
    from qtaim_gen.source.core import ddec6

    prov = provenance.load(folder)
    if "ddec6" in provenance.skipped(prov):
        logger.info("ddec6: recorded as permanently skipped - nothing to do")
        return True
    if restart and provenance.engine_current(prov, "ddec6") and _ddec6_result_path(folder):
        logger.info("ddec6: completed run found - skipping")
        return True

    # orca.wfx in either place: _wavefunction_path would return a root orca.wfn ahead of
    # generator/orca.wfx
    wf_path = next((p for p in (os.path.join(folder, "orca.wfx"), os.path.join(folder, "generator", "orca.wfx"))
                    if os.path.isfile(p) and os.path.getsize(p) > 0), None)
    if wf_path is None:
        logger.error("ddec6: needs orca.wfx, found %s", _wavefunction_path(folder))
        return False

    import numba
    from qtaim_gen.source.core.charge_engine import read_wfx

    # a recompute replaces the earlier result: its sidecar, timing and provenance entry go
    # first, so a failure below leaves nothing that would merge or validate as current
    _drop_ddec6(folder, logger)

    wfx = read_wfx(wf_path)
    natoms = int((wfx["zeff"] > 0.5).sum())
    if natoms > ddec6.MAX_ATOMS:
        _record_skipped(folder, {"ddec6": {"reason": f"natoms_above_{ddec6.MAX_ATOMS}", "by": "ddec6"}}, logger)
        return True

    numba.set_num_threads(max(1, min(n_threads, numba.config.NUMBA_NUM_THREADS)))
    start = time.time()
    try:
        out = ddec6.analyze(wfx, logger=logger)
    except ddec6.ChargemolStop as e:
        logger.warning("ddec6: Chargemol would stop on %s (%s); recording a permanent skip", wf_path, e)
        _record_skipped(folder, {"ddec6": {"reason": f"chargemol_stop: {e}", "by": "ddec6"}}, logger)
        return True
    except ddec6.PeakMemoryAboveLimit as e:
        logger.warning("ddec6: %s on %s; recording a permanent skip (clear it from provenance.json to retry "
                       "with more memory)", e, wf_path)
        _record_skipped(folder, {"ddec6": {"reason": f"est_peak_above_limit: {e}", "by": "ddec6"}}, logger)
        return True
    except Exception as e:
        logger.error("ddec6 failed on %s: %s", wf_path, e)
        return False
    elapsed = time.time() - start
    atomic_json_write(os.path.join(folder, DDEC6_JSON), out)
    _update_timing(folder, "ddec6", elapsed, logger)
    provenance.record_routines(folder, ["ddec6"], "ddec6", ENGINE_VERSION, spec={
        "chargemol": ddec6.CHARGEMOL_RELEASE, "grid_spacing_bohr": ddec6.PREFERRED_GRID_SPACING,
        "max_atoms": ddec6.MAX_ATOMS})
    provenance.record_engine(folder, "ddec6", out["_meta"])
    meta = out["_meta"]
    logger.info("ddec6: %d atoms, %d iterations in %.2f s", natoms, meta["n_iterations"], elapsed)
    if not meta["converged"] or not meta.get("spin_converged", True):
        logger.warning("ddec6: iteration cap reached without convergence in %s (valence %d, spin %s iterations); "
                       "stored with _meta.converged / spin_converged false, as Chargemol would print it",
                       folder, meta["n_iterations"], meta.get("spin_iterations"))
    return True


def _drop_ddec6(folder: str, logger: logging.Logger) -> None:
    """Remove a DDEC6 result: ddec6.json, the 'ddec6' timing, the merged 'ddec6' scheme in
    charge.json and ddec6_* entries in fuzzy_full.json and bond.json (root and generator/,
    which move_results merges) and the provenance entry."""
    removed = []
    for base in (folder, os.path.join(folder, "generator")):
        path = os.path.join(base, DDEC6_JSON)
        if os.path.isfile(path):
            os.remove(path)
            removed.append(path)
        for name, is_ddec6 in (("timings.json", lambda k: k == "ddec6"), ("charge.json", lambda k: k == "ddec6"),
                               ("fuzzy_full.json", lambda k: k.startswith("ddec6_")),
                               ("bond.json", lambda k: k.startswith("ddec6_"))):
            path = os.path.join(base, name)
            try:
                with open(path) as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            keys = [k for k in data if is_ddec6(k)] if isinstance(data, dict) else []
            if keys:
                for k in keys:
                    del data[k]
                atomic_json_write(path, data)
                removed.append(f"{path}:{','.join(keys)}")
    provenance.drop(folder, ["ddec6"])
    if removed:
        logger.info("ddec6: removed the earlier result before recomputing: %s", removed)


def _merge_ddec6(folder: str, move_results: bool, logger: logging.Logger) -> None:
    """Merge ddec6.json into charge.json (the 'ddec6' scheme), fuzzy_full.json (the
    ddec6_* features) and bond.json (ddec6_bond, ddec6_overlap_population), in generator/
    when move_results and present there, else in the root (as _run_orca_parse does).
    Additive and idempotent: parse_multiwfn rewrites these files from the per-step jsons,
    so this runs after every parse. Only a result that provenance.json records as current
    DDEC6 output is merged."""
    src = _ddec6_result_path(folder)
    if src is None:
        return
    if not provenance.engine_current(provenance.load(folder), "ddec6"):
        logger.warning("ddec6: %s is not recorded as current DDEC6 output in provenance.json; not merged", src)
        return
    with open(src) as f:
        result = json.load(f)
    merged = []
    for name, update in (("charge.json", {"ddec6": result["ddec6"]}), ("fuzzy_full.json", result.get("fuzzy", {})),
                         ("bond.json", result.get("bond", {}))):
        if not update:
            continue
        path = os.path.join(folder, name)
        gen = os.path.join(folder, "generator", name)
        if move_results and os.path.isfile(gen):
            path = gen
        if not os.path.isfile(path):
            logger.warning("ddec6: no %s to merge into in %s", name, folder)
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            logger.error("ddec6: unreadable %s (%s); not merged", path, e)
            continue
        data.update(update)
        atomic_json_write(path, data)
        merged.append(name)
    logger.info("ddec6: merged %s into %s", src, ", ".join(merged) or "nothing")


def _run_qtaim_engine(folder: str, n_threads: int, logger: logging.Logger, restart: bool = False) -> bool:
    """The QTAIM step with the QTAIM engine (core/cp_search.analyze: superset seeds,
    reseeding on a failing Poincare-Hopf sum, engine bond paths, exact Boys function)
    instead of Multiwfn. Writes CPprop.txt in Multiwfn's format, which parse_multiwfn
    and the CPprop integrity gates read unchanged, a qtaim.out with the engine banner
    and metadata (validation.qtaim_engine_meta), and a 'qtaim_engine' timing.
    A wavefunction with an ECP atom that has no EDF core density is recorded as a
    permanent QTAIM skip (its density, nuclear CPs and bond paths would be wrong)."""
    if "qtaim" in provenance.skipped(provenance.load(folder)):
        logger.info("qtaim_engine: QTAIM recorded as permanently skipped - not run")
        return True
    if restart:
        timings = {}
        for base in (os.path.join(folder, "generator"), folder):
            try:
                with open(os.path.join(base, "timings.json")) as f:
                    timings = json.load(f)
                break
            except (OSError, json.JSONDecodeError):
                continue
        if ((timings.get("qtaim_engine") or 0) > 0 and provenance.engine_current(provenance.load(folder), "qtaim")
                and _qtaim_output_complete(folder)):
            logger.info("qtaim_engine: completed run found - skipping")
            return True

    wf_path = _wavefunction_path(folder)
    if wf_path is None or not wf_path.endswith(".wfx"):
        logger.error("qtaim_engine: needs orca.wfx, found %s", wf_path)
        return False

    import numba
    from qtaim_gen.source.core import cp_search
    from qtaim_gen.source.core.charge_engine import ecp_atoms_without_edf

    _drop_engine_records(folder, ["qtaim_engine"], ["qtaim"])
    numba.set_num_threads(max(1, min(n_threads, numba.config.NUMBA_NUM_THREADS)))
    settings = {"seeds": "superset", "paths": "engine", "boys_mode": "exact"}
    start = time.time()
    try:
        wfx, _ = _load_wfx(wf_path, basis=False)
        missing = ecp_atoms_without_edf(wfx)
        if missing:
            _record_skipped(folder, {"qtaim": {"reason": "ecp_without_edf", "by": "qtaim_engine",
                                               "atoms": [int(a) + 1 for a in missing]}}, logger)
            return True
        res = cp_search.analyze(wfx, _load_wfx(wf_path)[1], **settings)
        cp_search.write_cpprop(os.path.join(folder, "CPprop.txt"), res, wfx)
    except Exception as e:
        logger.error("qtaim_engine failed on %s: %s", wf_path, e)
        return False
    elapsed = time.time() - start
    with open(os.path.join(folder, "qtaim.out"), "w") as f:
        f.write(cp_search.qtaim_engine_out(res, elapsed, settings))
    _update_timing(folder, "qtaim_engine", elapsed, logger)
    provenance.record_routines(folder, ["qtaim"], "qtaim_engine", ENGINE_VERSION, spec=settings)
    logger.info("qtaim_engine: %d CPs %s, Poincare-Hopf %d (all found %d) in %.2f s",
                len(res["pos"]), [int((res["type"] == t).sum()) for t in range(4)], res["poincare_hopf"],
                res["poincare_hopf_full_set"], elapsed)
    return True


def _run_surface_engine(
    folder: str,
    n_threads: int,
    logger: logging.Logger,
    restart: bool = False,
    full_set: int = 0,
) -> bool:
    """other_geometry, other_alie and, at full_set >= 2, other_esp with
    core/surface_engine.py: writes other_geometry.json, other_alie.json and
    other_esp.json (the flat payloads parse_other_doc_geometry and
    parse_other_doc_esp produce, compiled into other.json by parse_multiwfn), a
    'surface_engine' timing, an 'other_esp' timing when it computed the ESP surface,
    and a provenance entry per routine. On a restart it computes only the wanted
    routines generator/ lacks: those that are not current engine output (Multiwfn's,
    or from a version that left them out or changed them since) or whose values are not
    in other.json; move_results merges the new values into the stored other.json.
    An ESP surface failure keeps the ALIE and planarity results; the next pass retries
    it once, and a second failure records other_esp as permanently skipped."""
    prov = provenance.load(folder)
    wanted = _surface_engine_routines(full_set) - provenance.skipped(prov)
    gen = os.path.join(folder, "generator")
    have = frozenset()
    if restart:
        try:
            with open(os.path.join(gen, "other.json")) as f:
                other = json.load(f)
            have = frozenset(r for r in wanted if provenance.engine_current(prov, r)
                             and other.get(_OTHER_MARKER_KEYS[r]) is not None)
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            have = frozenset()
        if wanted <= have:
            logger.info("surface_engine: completed run found in generator/ - skipping")
            return True
    todo = wanted - have

    wf_path = _wavefunction_path(folder)
    if wf_path is None or not wf_path.endswith(".wfx"):
        logger.error("surface_engine: needs orca.wfx, found %s", wf_path)
        return False

    import numba
    from qtaim_gen.source.core import surface_engine
    from qtaim_gen.source.core.charge_engine import gpu_meta

    _drop_engine_records(folder, ["surface_engine"] + (["other_esp"] if "other_esp" in todo else []), todo)
    numba.set_num_threads(max(1, min(n_threads, numba.config.NUMBA_NUM_THREADS)))
    start = time.time()
    results, esp_s, esp_error = {}, None, None
    try:
        wf = _load_wfx(wf_path)
        if "other_geometry" in todo:
            results["other_geometry"] = (surface_engine.planarity(wf[0]["coords"], wf[0]["atnums"]), {})
        if "other_alie" in todo:
            results["other_alie"] = surface_engine.alie_surface(wf_path, wf=wf)
    except Exception as e:
        logger.error("surface_engine failed on %s: %s", wf_path, e)
        return False
    if "other_esp" in todo:
        t0 = time.time()
        try:
            results["other_esp"] = surface_engine.esp_surface(wf_path, wf=wf)
            esp_s = time.time() - t0
        except Exception as e:
            esp_error = f"{type(e).__name__}: {e}"
    elapsed = time.time() - start
    for routine, (payload, _) in results.items():
        atomic_json_write(os.path.join(folder, f"{routine}.json"), payload)
    _update_timing(folder, "surface_engine", elapsed, logger)
    if esp_s is not None:
        # the step's own timing, which validation expects at full_set >= 2
        _update_timing(folder, "other_esp", esp_s, logger)
    spec = {"other_geometry": {}, "other_alie": {"spacing_bohr": surface_engine.SPACING},
            "other_esp": {"spacing_bohr": surface_engine.ESP_SPACING, "boys_mode": "exact"}}
    for routine in sorted(results):
        provenance.record_routines(folder, [routine], "surface_engine", ENGINE_VERSION, spec=spec[routine])

    prev = (prov.get("engines") or {}).get("surface_engine") or {}
    failures = dict(prev.get("failures") or {})
    skip_recorded = False
    if esp_error:
        failures["other_esp"] = failures.get("other_esp", 0) + 1
        if failures["other_esp"] >= 2:
            _record_skipped(folder, {"other_esp": {"reason": f"esp_surface failed twice: {esp_error}",
                                                   "by": "surface_engine"}}, logger)
            skip_recorded = True
        else:
            logger.error("surface_engine: esp_surface failed on %s (%s); retried on the next pass",
                         wf_path, esp_error)
        # an earlier (e.g. Multiwfn) 'other_esp' timing must not vouch for the ESP fields, nor
        # its provenance entry: validation then fails until the retry
        for timings_path in (os.path.join(folder, "timings.json"), os.path.join(gen, "timings.json")):
            t = _safe_json_load(timings_path)
            if isinstance(t, dict) and t.pop("other_esp", None) is not None:
                atomic_json_write(timings_path, t)
        if not skip_recorded:
            provenance.drop(folder, ["other_esp"])
    else:
        failures.pop("other_esp", None)
    provenance.record_engine(folder, "surface_engine", {
        **gpu_meta(),
        "failures": failures,
        "surfaces": {**(prev.get("surfaces") or {}), **{r: m for r, (_, m) in results.items() if m}}})
    logger.info(
        "surface_engine: %s in %.2f s%s%s",
        sorted(results), elapsed,
        "".join(f"; {r} grid {m['grid']}, V/E/F {m['vef_after']}" for r, (_, m) in sorted(results.items()) if m),
        f"; kept {sorted(have & wanted)} from generator/" if have & wanted else "",
    )
    return esp_error is None or skip_recorded


def _run_engines(
    folder: str,
    n_threads: int,
    logger: logging.Logger,
    restart: bool = False,
    full_set: int = 0,
    qtaim_engine: bool = False,
    charge_engine: bool = False,
    engine_subprocess: bool = True,
    ddec6: bool = False,
) -> None:
    """The QTAIM engine, then the charge and surface engines, then DDEC6. With
    engine_subprocess (the local_threads runner, whose folders are threads of one process
    where concurrent engine runs serialized on the GIL and shared the process-wide BLAS
    limits) they run in a child process (core/engine_worker.py); otherwise in this worker
    process. DDEC6 always gets a child of its own. A child gets single-threaded BLAS and at
    most n_threads numba threads (fewer if NUMBA_NUM_THREADS is lower), and imports the same
    qtaim_gen as this process."""
    if not (qtaim_engine or charge_engine or ddec6):
        return
    if not engine_subprocess:
        try:
            if qtaim_engine:
                _run_qtaim_engine(folder, n_threads=n_threads, logger=logger, restart=restart)
                _release_device()
            if charge_engine:
                _run_charge_engine(folder, n_threads=n_threads, logger=logger, restart=restart, full_set=full_set)
                _release_device()
                _run_surface_engine(folder, n_threads=n_threads, logger=logger, restart=restart, full_set=full_set)
        finally:
            _release_wfx()
            _release_device()
        if not ddec6:
            return
        # DDEC6's density grids are the likeliest step to be killed for memory, which in this
        # process would take the worker and its other results down with it
        qtaim_engine = charge_engine = False

    import qtaim_gen
    from qtaim_gen.source.core.engine_worker import STEP_FAILED

    folder = os.path.abspath(folder)
    root = os.path.dirname(os.path.dirname(os.path.abspath(qtaim_gen.__file__)))
    numba_threads = max(1, n_threads)
    try:
        numba_threads = min(numba_threads, int(os.environ["NUMBA_NUM_THREADS"]))
    except (KeyError, ValueError):
        pass
    # PYTHONSAFEPATH (3.11+) and cwd=folder keep the working directory off the child's
    # sys.path: python -m puts it ahead of PYTHONPATH, so a checkout there would be imported
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "NUMBA_NUM_THREADS": str(numba_threads), "PYTHONSAFEPATH": "1",
           "PYTHONPATH": os.pathsep.join(p for p in (root, os.environ.get("PYTHONPATH")) if p)}
    # DDEC6 gets a child of its own: its density grids are the likeliest thing to be
    # killed for memory, and a kill drops the results of every step in the child
    groups = [(flags, keys) for flags, keys in (
        ((["--qtaim"] if qtaim_engine else []) + (["--charge"] if charge_engine else []),
         (["qtaim_engine"] if qtaim_engine else []) + (["charge_engine", "surface_engine"] if charge_engine else [])),
        (["--ddec6"] if ddec6 else [], ["ddec6"] if ddec6 else [])) if flags]
    for flags, keys in groups:
        cmd = [sys.executable, "-m", "qtaim_gen.source.core.engine_worker", folder,
               "--n_threads", str(n_threads), "--full_set", str(full_set)] + flags
        cmd += ["--restart"] if restart else []
        logger.info("engine steps in a child process: %s", " ".join(cmd[3:]))
        start = time.time()
        try:
            proc = subprocess.run(cmd, env=env, cwd=folder, capture_output=True, text=True)
        except OSError as e:
            logger.error("engine child process could not start: %s", e)
            return
        if proc.returncode == STEP_FAILED:
            logger.error("engine child: a step failed (logged above) after %.1f s; stderr tail:\n%s",
                         time.time() - start, proc.stderr[-3000:])
        elif proc.returncode != 0:
            # a crash, a kill (negative: the signal) or an uncaught exception. Drop the timings
            # of every engine in this child, here and in generator/ (move_results merges the two):
            # one from an earlier run would otherwise vouch for outputs the child half-wrote.
            logger.error("engine child exited with status %d after %.1f s; stderr tail:\n%s",
                         proc.returncode, time.time() - start, proc.stderr[-3000:])
            if proc.returncode == -signal.SIGKILL:
                logger.error("engine child was killed by SIGKILL, usually the out-of-memory killer (kernel or the "
                             "Slurm cgroup)%s", "; DDEC6 skips a molecule whose estimated peak memory is above the "
                             "limit, so the estimate was low here" if "ddec6" in keys else "")
            for timings_path in (os.path.join(folder, "timings.json"), os.path.join(folder, "generator", "timings.json")):
                try:
                    with open(timings_path) as f:
                        timings = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                present = [k for k in keys if k in timings] if isinstance(timings, dict) else []
                if present:
                    for k in present:
                        del timings[k]
                    atomic_json_write(timings_path, timings)
                    logger.error("removed engine timings %s from %s", present, timings_path)
            provenance.drop(folder, [r for r, e in ROUTINE_ENGINE.items() if e in keys])
        else:
            logger.info("engine child finished in %.1f s", time.time() - start)


def _run_orca_parse(
    folder: str,
    move_results: bool,
    logger: logging.Logger,
    delete_out: bool = False,
) -> None:
    """Parse orca.out -> orca.json + merge into charge.json/bond.json.

    Handles:
    - Both 'orca.out' and 'output.out' filenames (via shared find_orca_output_file)
    - Extracts orca.out from orca.tar.zst if not already on disk
    - Missing orca.out (skip silently)
    - Writes orca_parse timing into timings.json for checkpoint support
    - Atomic writes throughout including timings.json (crash-safe)
    - Optionally deletes orca.out after successful parse (28-114MB files)
    - Validates parse completeness before allowing deletion
    - Merge is additive/idempotent -- safe to re-run
    """
    from qtaim_gen.source.core.parse_orca import (
        parse_orca_output,
        write_orca_json,
        merge_orca_into_charge_json,
        merge_orca_into_bond_json,
        find_orca_output_file,
    )

    orca_out_path = find_orca_output_file(folder)
    extracted_from_archive = False
    if orca_out_path is None:
        # orca.out may still be inside the compressed archive
        if _extract_orca_out_from_archive(folder, logger):
            orca_out_path = find_orca_output_file(folder)
            extracted_from_archive = True
    if orca_out_path is None:
        logger.info("No orca.out found in %s -- skipping ORCA parse", folder)
        return

    t_start = time.time()
    try:
        orca_dict = parse_orca_output(orca_out_path)

        # Validate completeness before committing (protects against truncated .out files)
        if not _validate_parse_completeness(orca_dict):
            logger.warning(
                "ORCA parse produced incomplete result (%d keys) for %s -- "
                "keeping orca.out for retry",
                len(orca_dict),
                orca_out_path,
            )
            # Still write partial orca.json (partial data better than none)
            write_orca_json(folder, orca_dict)
            # Clean up extracted file - archive still has it for retry
            if extracted_from_archive:
                try:
                    os.remove(orca_out_path)
                except OSError:
                    pass
            return  # Do NOT delete, do NOT merge

        write_orca_json(folder, orca_dict)
        # Resolve merge targets: prefer generator/ when move_results=True,
        # fall back to root (normal flow where parse_multiwfn just wrote them)
        charge_path = os.path.join(folder, "charge.json")
        bond_path = os.path.join(folder, "bond.json")
        if move_results:
            gen_charge = os.path.join(folder, "generator", "charge.json")
            gen_bond = os.path.join(folder, "generator", "bond.json")
            if os.path.isfile(gen_charge):
                charge_path = gen_charge
            if os.path.isfile(gen_bond):
                bond_path = gen_bond
        merge_orca_into_charge_json(orca_dict, charge_path)
        merge_orca_into_bond_json(orca_dict, bond_path)
        elapsed = round(time.time() - t_start, 2)
        logger.info("Parsed orca.out in %.2f s (%d keys)", elapsed, len(orca_dict))

        # Write orca_parse timing into timings.json (atomic write for crash safety).
        # Merge generator/ (prior-run keys) with root (current-run keys); root wins
        # on conflict so a Level 1 restart doesn't lose newly-written L1 sub-job
        # timings to a stale generator/timings.json.
        gen_timings = os.path.join(folder, "generator", "timings.json")
        root_timings = os.path.join(folder, "timings.json")
        timings = {}
        if os.path.isfile(gen_timings) and os.path.getsize(gen_timings) > 0:
            try:
                with open(gen_timings, "r") as f:
                    timings.update(json.load(f))
            except json.JSONDecodeError:
                pass
        if os.path.isfile(root_timings) and os.path.getsize(root_timings) > 0:
            try:
                with open(root_timings, "r") as f:
                    timings.update(json.load(f))
            except json.JSONDecodeError:
                pass

        if timings:
            timings["orca_parse"] = elapsed
            atomic_json_write(root_timings, timings)
        provenance.record_routines(folder, ["orca"], "orca", parser_version=orca_dict.get("orca_parser_version"))

        # Delete orca.out AFTER successful parse + merge + timing checkpoint.
        # Always clean up if we extracted it from the archive (archive still has it).
        if delete_out or extracted_from_archive:
            try:
                os.remove(orca_out_path)
                logger.info("Deleted %s after successful parse", orca_out_path)
            except OSError as e:
                logger.warning("Could not delete %s: %s", orca_out_path, e)

    except Exception as e:
        logger.error("Error parsing orca.out in %s: %s", folder, e)
        # On error, clean up extracted file (archive still has it for retry)
        if extracted_from_archive:
            try:
                os.remove(orca_out_path)
            except OSError:
                pass


# Multiwfn (v3.8) error signatures we want to catch. If multiwfn upgrades and
# rephrases these strings, the .out file will start passing the substantive
# check again - re-pin in tests when we update multiwfn.
_MULTIWFN_ERROR_SIGNATURES = (
    "Error:",                         # banner-line errors, e.g. "Error: Unable to find the input file"
    "cannot be found, input again",   # stuck on interactive prompt loop
)


# Per-routine positive completion markers. Present in a .out only after the
# routine finished writing its result section. Used to catch runs killed
# mid-computation (walltime, OOM) whose .out has a clean banner + partial
# progress but no result table - e.g. chelpg killed mid-LIBRETA-ESP.
# Markers are strings the routine's own parser uses to locate the result
# block, so by construction a parsed-without-error .out contains them.
_STEP_COMPLETION_MARKERS = {
    "chelpg": "Center       Charge",  # parse_charge_chelpg trigger
}


def _is_substantive_step_out(path: str, order: str = None) -> bool:
    """True if a multiwfn .out file looks like a successful run.

    Rejects empty files and any file whose first 8 KB contains one of the
    multiwfn error signatures. Both signatures appear early in the file
    (banner + first prompt loop), so a single bounded read catches them.

    Completion is detected generically via `MULTIWFN_MENU_BANNER`: the
    main-menu banner must appear at least `MENU_BANNER_REQUIRED_COUNT`
    times (startup print + the script's final return-to-main-menu). This
    catches walltime-killed runs for every routine, whose head looks clean
    but whose result section was never reached.

    Routines in `_STEP_COMPLETION_MARKERS` must additionally contain their
    positive result-section marker.
    """
    if not os.path.isfile(path):
        return False
    try:
        size = os.path.getsize(path)
        if size == 0:
            return False
        with open(path, "rb") as f:
            head = f.read(8192).decode("utf-8", errors="replace")
    except OSError:
        return False
    if any(sig in head for sig in _MULTIWFN_ERROR_SIGNATURES):
        return False

    marker = _STEP_COMPLETION_MARKERS.get(order)
    marker_bytes = marker.encode("utf-8") if marker is not None else None

    # Stream in 1 MB chunks with per-pattern carries. A carry of
    # len(pattern)-1 bytes can never hold a complete occurrence, so
    # prepending it to the next chunk catches boundary-spanning matches
    # without double counting.
    banner_count = 0
    marker_found = marker_bytes is None
    banner_carry = b""
    marker_carry = b""
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    return False
                buf = banner_carry + chunk
                banner_count += buf.count(MULTIWFN_MENU_BANNER)
                banner_carry = buf[len(buf) - (len(MULTIWFN_MENU_BANNER) - 1):]
                if not marker_found:
                    mbuf = marker_carry + chunk
                    if marker_bytes in mbuf:
                        marker_found = True
                    else:
                        marker_carry = mbuf[len(mbuf) - (len(marker_bytes) - 1):]
                if banner_count >= MENU_BANNER_REQUIRED_COUNT and marker_found:
                    return True
    except OSError:
        return False


def _input_atomic_numbers(folder: str) -> Optional[list]:
    """Atomic numbers of the molecule from the folder's ORCA input (orca.inp or
    another *.inp), or None when no geometry can be read."""
    from rdkit import Chem

    names = sorted(f for f in os.listdir(folder) if f.endswith(".inp") and "property" not in f)
    names.sort(key=lambda f: f != "orca.inp")
    pt = Chem.GetPeriodicTable()
    for name in names:
        try:
            atoms = dft_inp_to_dict(os.path.join(folder, name))
            out = []
            for a in atoms.values():
                sym = "".join(c for c in a["element"] if c.isalpha())
                out.append(pt.GetAtomicNumber(sym[:1].upper() + sym[1:].lower()))
            return out
        except Exception:
            continue
    return None


def _chelpg_input(folder: str, stock: str, logger: logging.Logger) -> str:
    """Multiwfn input for CHELPG: the stock one, or, for a molecule with an
    actinide, one that loads CHELPG_RADII_FILE (written here) with the actinide
    radii of data/multiwfn.py. Falls back to the stock input when the elements
    cannot be read."""
    atnums = _input_atomic_numbers(folder)
    if atnums is None:
        logger.warning("chelpg: no readable ORCA input in %s, using Multiwfn's default radii", folder)
        return stock
    radii = chelpg_radii_file(atnums)
    if radii is None:
        return stock
    with open(os.path.join(folder, CHELPG_RADII_FILE), "w") as f:
        f.write(radii)
    logger.info("chelpg: actinide radii from %s in %s", CHELPG_RADII_FILE, folder)
    return CHELPG_INPUT_RADII_FILE


def _wavefunction_path(folder: str) -> Optional[str]:
    """Path of a non-empty orca.wfn or orca.wfx in folder/ or generator/, or None."""
    for base in (folder, os.path.join(folder, "generator")):
        # .wfx first: Multiwfn reads an open-shell .wfn as all-alpha.
        for ext in (".wfx", ".wfn"):
            wf = os.path.join(base, f"orca{ext}")
            try:
                if os.path.isfile(wf) and os.path.getsize(wf) > 0:
                    return wf
            except OSError:
                continue
    return None


_loaded_wfx = threading.local()


def _load_wfx(wf_path: str, basis: bool = True):
    """(wfx, basis) of a wfx file, parsed once per file version and thread: the QTAIM,
    charge and surface engines of a folder share them. One entry per thread (the local
    runner can run folders as threads of one process), keyed on the file's identity, so a
    rewritten wfx is parsed again; _run_engines releases it. The engines do not modify
    either dict. basis=False returns (wfx, None) without building the basis."""
    from qtaim_gen.source.core.charge_engine import prepare_basis, read_wfx

    key = _wfx_key(wf_path)
    if getattr(_loaded_wfx, "key", None) != key:
        _release_wfx()
        _loaded_wfx.value = (read_wfx(wf_path), None)
        _loaded_wfx.key = key
    if basis and _loaded_wfx.value[1] is None:
        _loaded_wfx.value = (_loaded_wfx.value[0], prepare_basis(_loaded_wfx.value[0]))
    return _loaded_wfx.value


def _wfx_key(wf_path: str) -> tuple:
    st = os.stat(wf_path)
    return (os.path.realpath(wf_path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _wfx_cached(wf_path: str) -> bool:
    """True when this thread holds the current parse of wf_path (an earlier engine read it)."""
    return getattr(_loaded_wfx, "key", None) == _wfx_key(wf_path)


def _release_wfx() -> None:
    """Drop this thread's shared wfx (a large job's coefficients are held twice)."""
    _loaded_wfx.key = _loaded_wfx.value = None


def _release_device() -> None:
    """On the device route (QTAIM_GEN_DEVICE), give the cached device memory of the engine
    that just ran back, before the next engine or folder (gpu_kernels.release)."""
    if os.environ.get("QTAIM_GEN_DEVICE"):
        from qtaim_gen.source.core import gpu_kernels

        gpu_kernels.release()


def _wavefunction_present(folder: str) -> bool:
    """True if a non-empty orca.wfn or orca.wfx exists in folder/ or generator/."""
    return _wavefunction_path(folder) is not None


def _normalize_wavefunction_name(
    folder: str, logger: logging.Logger
) -> Optional[str]:
    """Return the canonical wavefunction path, renaming a non-canonical one
    (e.g. a legacy orca5.wfn left by a conversion off orca5.gbw) into place.

    orca.wfn/orca.wfx are the only names the rest of the pipeline opens, so a
    differently-prefixed wavefunction is invisible to it while still being
    substantial enough to suppress reconversion. The extension is preserved -
    a .wfn is not renamed into a .wfx.
    """
    canonical = _wavefunction_path(folder)
    if canonical is not None:
        return canonical
    for name in sorted(os.listdir(folder)):
        if not name.endswith((".wfn", ".wfx")):
            continue
        src = os.path.join(folder, name)
        try:
            if not os.path.isfile(src) or os.path.getsize(src) == 0:
                continue
        except OSError:
            continue
        dst = os.path.join(folder, "orca" + os.path.splitext(name)[1])
        try:
            os.rename(src, dst)
        except OSError as e:
            logger.warning("Could not rename %s to %s: %s", src, dst, e)
            continue
        logger.info("Renamed non-canonical wavefunction %s to %s", name, dst)
        return dst
    return None


# def2 basis sets put an ECP on every element from Rb (Z=37) up. The wfx of
# such a system counts core electrons only if Multiwfn loaded the EDF library,
# so an all-electron expectation cannot be compared against it reliably.
# _FIRST_ECP_Z (37) is shared with validation's all-alpha classifier.


def _has_ecp_atoms(dft_dict: dict) -> bool:
    """True if any atom of the parsed input sits at or beyond _FIRST_ECP_Z.
    Such systems are exempt from electron-count and charge-sum checks: both
    are off by the core count whenever Multiwfn ran without the EDF library."""
    try:
        return any(
            _PERIODIC_TABLE.GetAtomicNumber(a["element"]) >= _FIRST_ECP_Z
            for a in dft_dict["mol"].values()
        )
    except Exception:
        return False


def _expected_electrons(dft_dict: dict) -> Optional[int]:
    """sum(Z) - net charge from the parsed input file; None when it cannot be
    computed or when any atom carries an ECP."""
    if _has_ecp_atoms(dft_dict):
        return None
    try:
        zs = [_PERIODIC_TABLE.GetAtomicNumber(a["element"]) for a in dft_dict["mol"].values()]
        return sum(zs) - int(dft_dict.get("charge", 0))
    except Exception:
        return None


def _wavefunction_electrons(path: str) -> Optional[float]:
    """Electron count a .wfx declares: <Number of Electrons> plus <Number of
    Core Electrons> (Multiwfn 3.8 writes both, the latter non-zero for ECP
    systems). Stops at <Primitive Centers>, so only the header is read; ORCA's
    own writer places the counts after <Nuclear Names>, Multiwfn's before.
    .wfn carries no core count, so it is not judged. None if unreadable."""
    if not path.endswith(".wfx"):
        return None
    total = 0.0
    found = False
    tag = None
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                s = line.strip()
                if tag is not None:
                    total += float(s.split()[0])
                    found = True
                    tag = None
                    continue
                if s in ("<Number of Electrons>", "<Number of Core Electrons>"):
                    tag = s
                    continue
                if s.startswith("<Primitive Centers>"):
                    break
    except (OSError, ValueError, IndexError):
        return None
    return total if found else None


_KEEP_ON_WAVEFUNCTION_DISCARD = {"orca.out", "output.out", "orca.json", "timings.json", "memory.json",
                                 provenance.PROVENANCE_FILE}
_COMPILED_JSONS = ("charge.json", "bond.json", "fuzzy_full.json", "other.json", "qtaim.json", QTAIM_CP_FILE,
                   "horton.json")
_DISCARD_SUFFIXES_ROOT = (".wfn", ".wfx", ".molden.input", ".out", ".json")
_DISCARD_SUFFIXES_GEN = (".wfn", ".wfx", ".out")
_DISCARD_NAMES_GEN = set(_COMPILED_JSONS) | {"out_files.zip", "CPprop.txt"}


def _discard_wavefunction_derived_outputs(folder: str, logger: logging.Logger) -> None:
    """Remove the wavefunction, the molden it came from, and everything
    computed from it: root `*.out`/`*.json` step files and CPprop.txt, and the
    compiled JSONs plus archived `.out` files in generator/. orca.json and
    timings.json are ORCA- or bookkeeping-derived and stay; provenance.json keeps
    only ORCA's entry."""
    gen = os.path.join(folder, "generator")
    prov = provenance.load(folder)
    provenance.drop(folder, (set(prov["routines"]) - {"orca"}) | provenance.skipped(prov), converter=True,
                    engines=True)
    targets = []
    for name in os.listdir(folder):
        if name in _KEEP_ON_WAVEFUNCTION_DISCARD:
            continue
        if name.endswith(_DISCARD_SUFFIXES_ROOT) or name == "CPprop.txt":
            targets.append(os.path.join(folder, name))
    if os.path.isdir(gen):
        for name in os.listdir(gen):
            if name in _DISCARD_NAMES_GEN or name.endswith(_DISCARD_SUFFIXES_GEN):
                targets.append(os.path.join(gen, name))
    for path in targets:
        try:
            os.remove(path)
            logger.info("Removed %s: derived from a wrong wavefunction", path)
        except OSError as e:
            logger.warning("Could not remove %s: %s", path, e)


# ORCA's per-element atomic-guess files (orca_atom95.gbw next to orca.gbw): one atom,
# never the molecule's wavefunction
_ATOM_GUESS_GBW = re.compile(r"_atom\d+\.gbw(\.zstd0)?$")


def _molecule_gbw(folder: str) -> Optional[str]:
    """The .gbw to convert: orca.gbw when present, else the first other .gbw in name
    order (a legacy orca5.gbw), never an atomic-guess file. None if there is none."""
    names = sorted(n for n in os.listdir(folder) if n.endswith(".gbw") and not _ATOM_GUESS_GBW.search(n))
    if not names:
        return None
    return os.path.join(folder, "orca.gbw" if "orca.gbw" in names else names[0])


def _gbw_source_present(folder: str, preprocess_compressed: bool = False) -> bool:
    """Whether the folder can regenerate a wavefunction: a non-empty .gbw, or a
    .gbw.zstd0 when preprocess_compressed is set (otherwise nothing extracts it).
    orca.tar.zst does not count: it holds orca.inp/orca.out, not the gbw, and
    neither do atomic-guess files (_ATOM_GUESS_GBW)."""
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if _ATOM_GUESS_GBW.search(name):
            continue
        if name.endswith(".gbw") or (preprocess_compressed and name.endswith(".gbw.zstd0")):
            try:
                if os.path.getsize(path) > 0:
                    return True
            except OSError:
                continue
    return False


def _reject_wavefunction_with_wrong_electron_count(
    folder: str, logger: logging.Logger, preprocess_compressed: bool = False
) -> bool:
    """Before anything else runs: if the wavefunction on disk holds a different
    number of nuclei than the input geometry (e.g. converted from an atomic-guess
    gbw), or declares a different electron count than the input implies (not
    judged with ECPs), discard it and every output derived from it. Returns True
    when that happened, so the caller runs every step fresh.

    Must run before compressed-input preprocessing and create_jobs: with the
    wfx gone, preprocessing extracts the .gbw again and create_jobs writes the
    conversion script. Skipped when no .gbw source is present, since nothing
    could regenerate the wavefunction; a compressed .gbw.zstd0 counts only
    when preprocess_compressed is set, otherwise nothing would extract it.
    """
    wf_path = _wavefunction_path(folder)
    if wf_path is None:
        return False
    try:
        dft_dict = get_charge_spin_n_atoms_from_folder(folder, logger=logger)
    except Exception:
        return False
    if not dft_dict or not dft_dict.get("mol"):
        return False
    problems = []
    nuclei = wfx_nuclei(wf_path) if wf_path.endswith(".wfx") else None
    if nuclei is not None and len(nuclei[0]) != len(dft_dict["mol"]):
        problems.append(f"{len(nuclei[0])} nuclei but the input has {len(dft_dict['mol'])} atoms")
    expected = _expected_electrons(dft_dict)
    observed = _wavefunction_electrons(wf_path)
    if expected is not None and observed is not None and abs(observed - expected) > 0.5:
        problems.append(f"{observed:.1f} electrons but the input implies {expected}")
    if not problems:
        return False
    if not _gbw_source_present(folder, preprocess_compressed):
        logger.error(
            "%s has %s, and no .gbw is available to reconvert from; leaving the folder as is",
            wf_path, "; ".join(problems),
        )
        return False
    logger.error(
        "%s has %s; discarding it and every output derived from it, rerunning all steps",
        wf_path, "; ".join(problems),
    )
    _discard_wavefunction_derived_outputs(folder, logger)
    return True


def _reject_wavefunction_from_other_converter(
    folder: str, native_convert: str, logger: logging.Logger, preprocess_compressed: bool = False
) -> Optional[bool]:
    """With native_convert: a wavefunction, or outputs computed from one, that another
    converter or the other mode produced (Multiwfn's convert step, or an older run with
    no converter record) is discarded with everything derived from it, so the folder is
    reconverted and recomputed instead of mixing converters. The converter is read from
    provenance.json and, when a wfx is on disk, from its <Title>.
    True when outputs were discarded (run every step fresh), False when nothing needed
    doing, None when the folder cannot be redone (no .gbw to reconvert from)."""
    want = f"native:{native_convert}"
    gen = os.path.join(folder, "generator")
    tags = set()
    for base in (folder, gen):
        p = _safe_json_load(os.path.join(base, provenance.PROVENANCE_FILE))
        tag = provenance.converter_tag(p) if isinstance(p, dict) else None
        if tag:
            tags.add(tag)
    wf_path = _wavefunction_path(folder)
    title = None
    if wf_path is not None and wf_path.endswith(".wfx"):
        with open(wf_path, errors="replace") as f:
            head = [next(f, "") for _ in range(2)]
        title = head[1].strip() if head[0].strip() == "<Title>" else None
    has_outputs = any(os.path.isfile(os.path.join(gen, n)) for n in ("charge.json", "qtaim.json", "fuzzy_full.json"))
    problems = []
    if tags - {want}:
        problems.append(f"provenance.json records {sorted(tags - {want})}")
    if wf_path is not None and title != NATIVE_WFX_TITLE[native_convert]:
        problems.append(f"{os.path.basename(wf_path)} written by {title!r}")
    if not tags and wf_path is None and has_outputs:
        problems.append("outputs with no record of their wavefunction converter")
    if not problems:
        return False
    if not _gbw_source_present(folder, preprocess_compressed):
        logger.error("%s: %s, and no .gbw to reconvert from with --native_convert %s",
                     folder, "; ".join(problems), native_convert)
        return None
    logger.warning("%s: %s; discarding the wavefunction and every output derived from it for --native_convert %s",
                   folder, "; ".join(problems), native_convert)
    _discard_wavefunction_derived_outputs(folder, logger)
    return True


ALLALPHA_WFN_SUFFIX = ".allalpha"


def _prepare_allalpha_qtaim_rerun(
    folder: str, wfx: bool, preprocess_compressed: bool, logger: logging.Logger,
    recheck_allalpha_qtaim: bool = True, recheck_cp_labels: bool = False,
) -> bool:
    """Set a folder with an all-alpha qtaim.json up for a QTAIM rerun from a .wfx.

    With recheck_cp_labels a mislabeled record of an unrestricted calculation gets the same
    treatment: it reruns QTAIM, and run_jobs refuses an unrestricted .wfn.

    Every .wfn (folder and generator/) is set aside as *.wfn.allalpha and the loose CPprop.txt and
    qtaim.out are removed, so the reparse cannot rebuild the record, extraction rebuilds a .wfx from
    the gbw source, and the old banner cannot outrank the rerun's qtaim.out. The set-aside file is
    removed by clean_jobs once validation passes, and by clean_omol. A sound record is left alone
    (run_jobs refuses to run QTAIM from an unrestricted .wfn under the flag).
    False (do not run) when the record could only be reproduced: no --wfx, or no .wfx and no gbw
    source. True otherwise.
    """
    from qtaim_gen.source.utils.fuzzy_recheck import unrestricted_input

    dft_dict = get_charge_spin_n_atoms_from_folder(folder, logger=logger)
    mult = int(dft_dict["spin"]) if (dft_dict and dft_dict.get("spin") is not None) else None
    n_electrons = all_electron_count(dft_dict) if dft_dict else None
    if recheck_allalpha_qtaim and qtaim_copy_has_all_alpha_defect(folder, n_electrons=n_electrons, mult=mult):
        what = "all-alpha qtaim.json"
    elif (recheck_cp_labels and dft_dict and dft_dict.get("mol")
          and ((mult is not None and mult > 1) or unrestricted_input(folder))
          and qtaim_copy_has_mislabeled_cps(folder, atoms={int(i): a["pos"] for i, a in dft_dict["mol"].items()})):
        what = "mislabeled unrestricted qtaim.json"
    else:
        # a sound record is left alone: setting its .wfn aside made extraction unpack and
        # decompress folders that then returned early as valid
        return True
    if not wfx:
        logger.error("%s in %s needs --wfx; not running", what, folder)
        return False
    existing = _wavefunction_path(folder)
    if not (existing is not None and existing.endswith(".wfx")) and not _gbw_source_present(
        folder, preprocess_compressed
    ):
        logger.error("%s in %s and no .wfx or gbw source to rerun from; not running", what, folder)
        return False
    for base in (folder, os.path.join(folder, "generator")):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if name.endswith(".wfn"):
                os.replace(path, path + ALLALPHA_WFN_SUFFIX)
                logger.info("%s: set %s aside before QTAIM", what, path)
            elif name in ("CPprop.txt", "qtaim.out"):
                # a loose qtaim.out would outrank the rerun's copy in out_files.zip
                os.remove(path)
                logger.info("%s: removed %s before the QTAIM rerun", what, path)
    return True


def _qtaim_output_complete(
    folder: str,
    n_atoms: Optional[int] = None,
    check_bcp_count: bool = False,
    bcp_tolerance: int = 2,
    require_qtaim_provenance: bool = False,
    recheck_allalpha_qtaim: bool = False,
    recheck_cp_labels: bool = False,
    n_electrons: Optional[int] = None,
    mult: Optional[int] = None,
    atoms: Optional[dict] = None,
    enforce_poincare_hopf: bool = False,
) -> bool:
    """Whether qtaim.json looks complete enough to skip the QTAIM step.

    A non-empty qtaim.json is not sufficient. Multiwfn numbers nuclear CPs
    first, so a record truncated in the bond-CP tail -- or one carrying every
    nuclear CP and no bond CPs at all -- is still a well-formed, non-empty file.
    Accepting it made the restart path contradict the validator: the step was
    skipped as "data verified" and the same job then failed validation for
    having no bond critical points, every pass, forever.

    Rejects (forcing a rerun) when the nuclear-CP count disagrees with the atom
    count, or a multi-atom system has no bond CPs. With check_bcp_count it also
    consults qtaim.out, rejecting a run whose CP search or CPprop.txt export
    never finished or whose stored bond-CP count falls short of what Multiwfn
    reported; conversely, an empty BCP set is then acceptable when a complete
    run itself reported none (genuinely non-interacting fragments). With
    recheck_allalpha_qtaim it rejects an all-alpha or partly all-alpha record,
    the same rule validation_checks applies: any defective copy (root or
    generator/) rejects, so the gate, the validator and the pre-extraction
    cleanup can never disagree about a folder. With recheck_cp_labels it
    rejects a record whose nuclear CP sits on another atom, again on either copy
    (atoms: {index: position}, read from the geometry input when not given).
    With enforce_poincare_hopf it rejects a record whose n - b + r - c != 1 from a
    standard search, as validate_qtaim_dict does; gbw_analysis then reruns QTAIM
    with the exhaustive search, whose result is accepted whatever the sum.
    """
    if recheck_allalpha_qtaim and qtaim_copy_has_all_alpha_defect(folder, n_electrons=n_electrons, mult=mult):
        return False
    if recheck_cp_labels and qtaim_copy_has_mislabeled_cps(folder, atoms=atoms):
        return False
    for base in (folder, os.path.join(folder, "generator")):
        path = os.path.join(base, "qtaim.json")
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            continue
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not data:
            continue

        n_ncp = sum(1 for k in data if k != "_meta" and "_" not in k)
        n_bcp = sum(1 for k in data if k != "_meta" and "_" in k)
        if n_atoms is not None and n_ncp != n_atoms:
            return False
        status = None
        if (n_atoms if n_atoms is not None else 2) > 1 and n_bcp == 0:
            # Under check_bcp_count, an empty BCP set backed by a *complete*
            # run defers to the reported-count logic below: a run that itself
            # found zero (or only unstorable) bond CPs is deterministic, and
            # rerunning it forever cannot change the record (far-separated
            # fragments legitimately have none). Must match the validator or
            # the step reruns on every pass while validation keeps passing.
            if not check_bcp_count:
                return False
            status = qtaim_run_status(folder)
            if not (
                status["have_qtaim_out"]
                and status["search_done"]
                and status["export_done"]
            ):
                return False
        if require_qtaim_provenance:
            if status is None:
                status = qtaim_run_status(folder)
            if not status["have_qtaim_out"]:
                # no qtaim.out means completeness is unverifiable; must match
                # the validator or the step is skipped and then fails validation
                return False
        # same rule as validate_qtaim_dict: a damaged root CPprop.txt always reruns
        # QTAIM, any damaged copy (the archived one included) under check_bcp_count
        if qtaim_cpprop_problems(folder, root_only=not check_bcp_count):
            return False
        if check_bcp_count:
            if status is None:
                status = qtaim_run_status(folder)
            if status["have_qtaim_out"]:
                # search_done too, not just export_done: a qtaim.out with the
                # export marker but no parseable CP count line fails the
                # validator, so skipping here would be skip-then-fail forever
                if not status["search_done"] or not status["export_done"]:
                    return False
                # Must use the same tolerance the validator does, or the
                # restart path reruns records validation is happy to accept --
                # which is how a repair campaign ends up looping forever.
                reported = status["reported_bcp"]
                if reported is not None and reported - n_bcp > bcp_tolerance:
                    # Raw count first: it is an upper bound on the storable
                    # count, so a raw deficit inside the tolerance guarantees
                    # the exact one is too. Only past that is it worth reading
                    # CPprop.txt back out of out_files.zip.
                    from qtaim_gen.source.utils.validation import storable_bcp_count

                    storable = storable_bcp_count(folder)
                    expected = storable if storable is not None else reported
                    if expected - n_bcp > bcp_tolerance:
                        return False
        if enforce_poincare_hopf and poincare_hopf_needs_exhaustive(qtaim_poincare_hopf(data, folder)):
            return False
        return True

    # No usable qtaim.json. parse_multiwfn writes it only after every step has
    # run, so a job killed between the qtaim step and the final parse holds
    # complete raw output and no json; that must count as done.
    return _qtaim_raw_output_complete(folder, n_atoms=n_atoms, enforce_poincare_hopf=enforce_poincare_hopf)


def _qtaim_raw_output_complete(
    folder: str, n_atoms: Optional[int] = None, enforce_poincare_hopf: bool = False
) -> bool:
    """Root qtaim.out carries both completion markers and root CPprop.txt holds
    one nuclear CP per atom, so parse_multiwfn can build qtaim.json from it."""
    cpprop = os.path.join(folder, "CPprop.txt")
    qtaim_out = os.path.join(folder, "qtaim.out")
    try:
        if not (
            os.path.isfile(qtaim_out)
            and os.path.isfile(cpprop)
            and os.path.getsize(cpprop) > 0
        ):
            return False
    except OSError:
        return False
    # qtaim_run_status reads the root qtaim.out first, which is the one that
    # exists here, so the status describes the same run as CPprop.txt.
    status = qtaim_run_status(folder)
    if not (status["search_done"] and status["export_done"]):
        return False
    # parse_multiwfn refuses a damaged CPprop.txt, so it is not usable output
    try:
        with open(cpprop, "rb") as f:
            data = f.read()
    except OSError:
        return False
    if cpprop_integrity(data, reported_bcp=status["reported_bcp"]):
        return False
    if enforce_poincare_hopf and poincare_hopf_needs_exhaustive(
            qtaim_topology_meta(data, read_qtaim_out(folder))):
        return False
    if n_atoms is None:
        return True
    try:
        atoms, _ = only_atom_cps(get_qtaim_descs(cpprop))
    except Exception:
        return False
    return len(atoms) == n_atoms


# |sum(atomic charges) - net charge| above this means the run did not see the
# full electron density (e.g. a wavefunction exported from a truncated molden:
# Hirshfeld "charges" of 3.7 on carbon summing to hundreds). Grid partitions
# normally close to within 0.01 e.
_CHARGE_SUM_TOLERANCE = 0.5


def _step_out_parses(
    path: str,
    order: str,
    fuzzy_routines: Optional[set] = None,
    n_atoms: Optional[int] = None,
    charge: Optional[int] = None,
) -> bool:
    """Whether a banner-complete `.out` actually yields usable data.

    The menu-banner check only proves Multiwfn reached the end of the script.
    A run against a broken wavefunction gets there too, printing overflowed
    `************` fields that fail to parse or populations that sum to
    hundreds; skipping such a step as "data verified" meant the folder failed
    validation on every pass while nothing was ever recomputed.
    """
    try:
        data = _parse_routine_out(order, path, fuzzy_routines)
    except Exception:
        return False
    if data is None:
        return True  # no parser for this routine; the banner check is all we have
    if "charge" not in data:
        # bond/fuzzy/other tables. An empty bond-order table is legitimate
        # only where validate_bond_dict also exempts it: 1- or 2-atom systems.
        if data:
            return True
        return n_atoms is not None and n_atoms <= 2
    charges = data["charge"]
    # The non-separate "charge" routine nests one table per scheme.
    nested = bool(charges) and all(isinstance(v, dict) for v in charges.values())
    tables = list(charges.values()) if nested else [charges]
    for table in tables:
        if not table:
            return False
        if n_atoms is not None and len(table) != n_atoms:
            return False
        if charge is not None:
            try:
                total = sum(float(v) for v in table.values())
            except (TypeError, ValueError):
                return False
            if abs(total - charge) > _CHARGE_SUM_TOLERANCE:
                return False
    return True


def _poincare_hopf_needs_escalation(folder: str, logger: logging.Logger) -> bool:
    """Whether a QTAIM rerun in this folder must use the exhaustive search: its record
    fails Poincare-Hopf from a standard search (poincare_hopf_needs_exhaustive), or
    already came from the exhaustive search (kept, so a rerun for another reason does
    not fall back to standard and escalate again). Reads the copy the restart gate
    reads (_qtaim_output_complete: root then generator/, skipping empty files), else
    the raw CPprop.txt, so it must run while the old record is still on disk."""
    record = None
    for base in (folder, os.path.join(folder, "generator")):
        path = os.path.join(base, "qtaim.json")
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            continue
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data:
            record = data
            break
    topology = qtaim_poincare_hopf(record, folder)
    if topology is not None and topology.get("qtaim_search") == QTAIM_SEARCH_EXHAUSTIVE:
        logger.info("QTAIM record in %s came from the exhaustive search; any rerun keeps it", folder)
        return True
    if not poincare_hopf_needs_exhaustive(topology):
        return False
    logger.warning(
        "Poincare-Hopf sum %s != 1 %s from a %s search in %s: rerunning QTAIM with the "
        "exhaustive search", topology["poincare_hopf"], topology.get("cp_counts"),
        topology.get("qtaim_search") or "unknown", folder,
    )
    return True


def _has_usable_step_output(
    folder: str,
    order: str,
    n_atoms: Optional[int] = None,
    check_bcp_count: bool = False,
    bcp_tolerance: int = 2,
    require_qtaim_provenance: bool = False,
    charge: Optional[int] = None,
    fuzzy_routines: Optional[set] = None,
    recheck_allalpha_qtaim: bool = False,
    recheck_cp_labels: bool = False,
    enforce_poincare_hopf: bool = False,
    n_electrons: Optional[int] = None,
    mult: Optional[int] = None,
    atoms: Optional[dict] = None,
) -> bool:
    """Check whether a sub-job appears to have produced usable output on disk.

    Primary signal: `.out` file must be substantive (see `_is_substantive_step_out`)
    and must parse into usable data: right atom count, charges summing to the
    net charge (see `_step_out_parses`).
    Fallback: if `.out` is absent (cleaned up after a prior successful run), a
    non-empty per-step `.json` is accepted. A bad `.out` (error signature) blocks
    the `.json` fallback - stale intermediate JSONs must not mask a failed run.

    Special case for `convert`: this step has no analytical output - its
    purpose is to produce `orca.wfn`/`orca.wfx` from `orca.molden.input`. Skip
    only if a non-empty wavefunction file exists; otherwise re-run regardless
    of whether `convert.out` looks substantive.
    """
    # TODO: if more side-effect steps are added (convert is the only one
    # today), replace this branch with a {step: artifact} registry instead of
    # accumulating elif's here.
    if order == "convert":
        return _wavefunction_present(folder)

    # qtaim.json can be non-empty yet incomplete, so presence is not enough
    if order == "qtaim":
        return _qtaim_output_complete(
            folder,
            n_atoms=n_atoms,
            check_bcp_count=check_bcp_count,
            bcp_tolerance=bcp_tolerance,
            require_qtaim_provenance=require_qtaim_provenance,
            recheck_allalpha_qtaim=recheck_allalpha_qtaim,
            recheck_cp_labels=recheck_cp_labels,
            enforce_poincare_hopf=enforce_poincare_hopf,
            n_electrons=n_electrons,
            mult=mult,
            atoms=atoms,
        )

    for base in (folder, os.path.join(folder, "generator")):
        out_path = os.path.join(base, f"{order}.out")
        if os.path.isfile(out_path):
            if _is_substantive_step_out(out_path, order=order) and _step_out_parses(
                out_path,
                order,
                fuzzy_routines=fuzzy_routines,
                n_atoms=n_atoms,
                charge=charge,
            ):
                return True
            # .out present but bad - don't trust stale .json in this location
        else:
            # .out absent (cleaned up after a prior successful run) - .json is the only artifact
            json_path = os.path.join(base, f"{order}.json")
            try:
                if os.path.isfile(json_path) and os.path.getsize(json_path) > 0:
                    with open(json_path, "r") as _f:
                        if json.load(_f):
                            return True
            except (OSError, json.JSONDecodeError):
                pass
    return False


# Fuzzy compiled entries store n_atoms regular atoms plus two summary rows
# ("sum" and "abs_sum"); validate_fuzzy_dict pins the count at n_atoms + 2.
_FUZZY_EXTRA_ENTRIES = 2

# One field per other_* op that only that op writes into other.json. Used to
# decide the op's own section is present, since other.json is a flat merge of
# all other_* parsers (see parse_other_doc_geometry / parse_other_doc_esp).
_OTHER_MARKER_KEYS = {
    "other_geometry": "mpp_full",
    "other_alie": "ALIE_Volume",
    "other_esp": "ESP_Volume",
}


def _compiled_data_present(
    folder: str,
    order: str,
    compiled_map: dict,
    n_atoms: Optional[int] = None,
    fuzzy_routines: Optional[set] = None,
    charge: Optional[int] = None,
) -> bool:
    """Return True if compiled JSON output for `order` exists and looks complete.

    Checks both the job root (in-progress run) and the generator/ subfolder
    (completed prior run after move_results_to_folder).

    When `n_atoms` is supplied, the per-atom count is verified against the
    same expectation the validator enforces (charge: exactly `n_atoms`;
    fuzzy: exactly `n_atoms + _FUZZY_EXTRA_ENTRIES`). Without this length
    check a partial write -- e.g. chelpg killed mid-table after writing 30
    of 142 atoms -- would be treated as "data verified", the restart would
    skip the routine, and the validator would fail forever on the next pass.

    Args:
        folder: Job folder path.
        order: Operation name (e.g. 'hirshfeld', 'becke_fuzzy_density').
        compiled_map: Maps operation name → (compiled_json_filename, key_or_None).
            key=None for other_dict ops where other.json stores scalar fields
            via dict.update(), not keyed by operation name.
        n_atoms: Atom count from the input file; enables length-based
            completeness checks. None falls back to legacy bool-only check.
        fuzzy_routines: Set of routine names that go into fuzzy_full.json.
            Required to apply the `n_atoms + 2` fuzzy length expectation
            (compiled_map alone can't distinguish bond vs. fuzzy ops since
            both use the `else` branch below).
        charge: Net charge from the input file; a compiled charge table whose
            values do not sum to it within _CHARGE_SUM_TOLERANCE is treated
            as missing, the same test `_step_out_parses` applies to the .out.
    """
    if order not in compiled_map:
        return False
    entry = compiled_map[order]
    json_name = entry[0]
    key = entry[1]
    sub_key = entry[2] if len(entry) > 2 else None
    fuzzy_routines = fuzzy_routines or set()
    for base in [folder, os.path.join(folder, "generator")]:
        json_path = os.path.join(base, json_name)
        if not os.path.exists(json_path) or os.path.getsize(json_path) == 0:
            continue
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
            if key is None:
                # other ops with no marker key: just verify the compiled JSON is non-empty
                if data:
                    return True
            elif json_name == "other.json":
                # other ops: scalar fields merged flat, so test the op's own
                # marker field by presence, not truthiness (mpp can be 0.0)
                if isinstance(data, dict) and data.get(key) is not None:
                    return True
            elif sub_key is not None:
                # charge ops: {"<op>": {"charge": {...}, ...}} - check the nested sub-key
                # avoids false-positive when op-level dict exists but charge dict is empty
                charges = data.get(key, {}).get(sub_key)
                if not charges:
                    continue
                if n_atoms is not None and len(charges) != n_atoms:
                    continue  # partial entry - treat as missing, force rerun
                if charge is not None:
                    try:
                        total = sum(float(v) for v in charges.values())
                    except (TypeError, ValueError):
                        continue
                    if abs(total - charge) > _CHARGE_SUM_TOLERANCE:
                        continue  # garbage wavefunction run - force rerun
                return True
            else:
                # bond/fuzzy ops: key value is the data dict directly
                payload = data.get(key)
                if not payload:
                    continue
                if (
                    n_atoms is not None
                    and order in fuzzy_routines
                    and len(payload) != n_atoms + _FUZZY_EXTRA_ENTRIES
                ):
                    continue  # partial fuzzy table - force rerun
                return True
        except (json.JSONDecodeError, OSError):
            continue
    return False


def gbw_analysis(
    folder: str,
    multiwfn_cmd: str,
    orca_2mkl_cmd: str,
    separate: bool = True,
    parse_only: bool = False,
    clean: bool = True,
    overwrite: bool = True,
    orca_6: bool = True,
    restart: bool = False,
    debug: bool = False,
    logger: Optional[logging.Logger] = None,
    mem: int = 400000000,
    n_threads: int = 4,
    prof_mem: bool = False,
    preprocess_compressed: bool = False,
    full_set: int = 0,
    move_results: bool = True,
    patch_path: bool= False,
    check_orca: bool = False,
    check_bcp_count: bool = False,
    bcp_tolerance: int = 2,
    require_qtaim_provenance: bool = False,
    wfx: bool = True,
    exhaustive_qtaim: bool = False,
    subprocess_env: Optional[dict] = None,
    patch_timings: bool = False,
    horton_python: str = "",
    recheck_fuzzy: bool = False,
    charge_engine: bool = False,
    qtaim_engine: bool = False,
    recheck_allalpha_qtaim: bool = False,
    recheck_cp_labels: bool = False,
    enforce_poincare_hopf: bool = False,
    engine_subprocess: bool = True,
    native_convert: Optional[str] = None,
    ddec6: bool = False,
) -> None:
    """
    Run a full analysis on a folder of gbw files
    Takes:
        folder(str): folder to analyze
        multiwfn_cmd(str): command to run multiwfn
        orca_2mkl_cmd(str): command to run orca_2mkl
        separate(bool): whether to separate the analysis into different files
        parse_only(bool): whether to only parse the files
        clean(bool): whether to clean
        overwrite(bool): whether to overwrite the output files
        orca_6(bool): whether calc is from orca6
        restart(bool): whether to restart from the last step using timings.json
        debug(bool): whether to run a minimal set of jobs
        logger(logging.Logger): logger to log messages
        mem(int): memory to use for the analysis in bytes
        n_threads(int): number of threads to use for the analysis
        prof_mem(bool): whether to profile memory usage during the analysis
        preprocess_compressed(bool): whether to preprocess compressed files (not implemented yet)
        full_set(int): refined set of cheaper calcs or full set of analysis
        move_results(bool): whether to move results to a single results folder after analysis
        wfx(bool): whether to use .wfx format instead of .wfn for conversion
        horton_python(str): python interpreter of the separate horton environment;
            non-empty enables the HORTON charge engine post-step (default off)
        check_bcp_count(bool): reject qtaim.json records holding fewer bond
            critical points than Multiwfn reported in qtaim.out
        recheck_fuzzy(bool): before anything else, repair physically wrong
            fuzzy integrations / unrestricted fuzzy bond orders by reparsing the
            archived output where it is trustworthy, and invalidate the rest
            so the restart reruns only those steps (implies restart)
        qtaim_engine(bool): run the QTAIM step with core/cp_search.py instead of
            Multiwfn (CPprop.txt and qtaim.out written in Multiwfn's format); validation
            then requires a qtaim_engine timing. Engine records never escalate to
            Multiwfn's exhaustive search.
        charge_engine(bool): compute ENGINE_ROUTINES (charges, fuzzy density/
            spin, fuzzy_bond) with core/charge_engine.py instead of Multiwfn;
            validation then requires a charge_engine timing, so folders whose
            data came from Multiwfn are recomputed
        engine_subprocess(bool): run the qtaim_engine / charge_engine steps in a child
            process (core/engine_worker.py) instead of this one; no effect without them
        recheck_cp_labels(bool): treat a qtaim.json whose nuclear CP sits on another
            atom (parsed before the exact-index mapper fix) as incomplete and rerun
            the QTAIM step (implies restart)
        enforce_poincare_hopf(bool): treat a qtaim.json whose n - b + r - c != 1 from a
            standard CP search as incomplete and rerun QTAIM with the exhaustive search
            (implies restart); the exhaustive result is accepted whatever its sum
        recheck_allalpha_qtaim(bool): treat an all-alpha qtaim.json (decided by
            the qtaim.out banner of a finished run, else the densities) as
            incomplete and rerun QTAIM from a .wfx. Before extraction the
            unrestricted .wfn is set aside (*.wfn.allalpha, removed after
            validation passes) and the loose CPprop.txt and qtaim.out are
            removed, so neither the reparse nor the rerun can reproduce the
            record (needs wfx and a gbw source; implies restart)
        ddec6(bool): also run DDEC6 (core/ddec6.py, a port of Chargemol) in the engine step
            and merge it into charge.json ('ddec6') and fuzzy_full.json (ddec6_* features);
            validation then requires it unless recorded as permanently skipped (above
            ddec6.MAX_ATOMS atoms, or a wavefunction on which Chargemol stops). Needs wfx
        native_convert(str): write orca.wfx from orca_2mkl's molden with
            core/wavefunction.py instead of Multiwfn's convert step. "fixed" gives ORCA's
            h functions their sign on both spins; "multiwfn_h" reproduces Multiwfn's
            alpha-only flip, for parity checks. Needs wfx
    Writes:
        - settings.ini file with memory and n_threads
        - jobs for conversion to wfn/wfx and multiwfn analysis
        - timings.json file with timings for each step
        - bond.json, charge.json, fuzzy_full.json, qtaim.json, other.json files with parsed data
    Returns:
        - tf_validation(bool): whether the analysis was successful
    """
    if native_convert and (native_convert not in NATIVE_CONVERT_MODES or not wfx):
        raise ValueError(f"native_convert={native_convert!r} needs wfx=True and one of {NATIVE_CONVERT_MODES}")

    if logger is None:
        logger = setup_logger(folder)
    logger.info("Starting gbw_analysis in folder: {}".format(folder))

    if not os.path.exists(folder):
        print("Folder does not exist")
        logger.error("Folder does not exist: {}".format(folder))
        return False

    # on every pass: a wrong wavefunction (wrong molecule or electron count) is
    # reused by a plain rerun too, since conversion only runs without one
    if not parse_only:
        if _reject_wavefunction_with_wrong_electron_count(
            folder, logger, preprocess_compressed=preprocess_compressed
        ):
            restart = False
    if native_convert and not parse_only:
        redo = _reject_wavefunction_from_other_converter(
            folder, native_convert, logger, preprocess_compressed=preprocess_compressed
        )
        if redo is None:
            logger.info("Validation status: False")
            return False
        if redo:
            restart = False

    # Runs before extraction: removing an unrestricted orca.wfn here (open shell,
    # or a UKS singlet's fuzzy_bond) is what lets preprocess_compressed rebuild
    # the wavefunction as .wfx.
    if recheck_fuzzy and not parse_only:
        from qtaim_gen.source.utils.fuzzy_recheck import recheck_fuzzy as _recheck

        _dft = get_charge_spin_n_atoms_from_folder(folder, logger=logger)
        if _dft and _dft.get("spin") is not None:
            _report = _recheck(
                folder, int(_dft["spin"]), logger=logger, wfx=wfx,
                preprocess_compressed=preprocess_compressed,
                skip_routines=_skip_routines(folder, full_set, charge_engine),
            )
            if not _report["ok"]:
                logger.error("recheck_fuzzy: %s - not running", _report["wavefunction"])
                return False
        else:
            logger.warning("recheck_fuzzy: multiplicity unreadable in %s - recheck skipped", folder)

    # Also before extraction: a rejected all-alpha record came from an unrestricted
    # .wfn, and the loose CPprop.txt holds the same values, so the reparse below
    # would rebuild it and a rerun from that .wfn would reproduce it.
    if (recheck_allalpha_qtaim or recheck_cp_labels) and not parse_only:
        if not _prepare_allalpha_qtaim_rerun(
            folder, wfx, preprocess_compressed, logger,
            recheck_allalpha_qtaim=recheck_allalpha_qtaim, recheck_cp_labels=recheck_cp_labels,
        ):
            return False

    # check if there is a .wfn or .gbw file in the folder. If there is an
    # option to preprocess compressed files
    if preprocess_compressed:
        logger.info("Preprocessing compressed files in folder: {}".format(folder))
        # Extraction exists to produce a usable wavefunction, so gate on that
        # directly. Counting names ending in .inp/.wfn/.wfx was not the same
        # test: a stale orca5.wfn alongside orca.inp reached the old threshold
        # of two files while leaving the folder with no orca.wfn/orca.wfx, so
        # the .gbw was never extracted and the orca5 sweep below - the only
        # code that removes orca5.wfn - never ran either.
        extracted = False
        wf_path = _normalize_wavefunction_name(folder, logger)
        if wf_path is not None:
            logger.info(
                "Found usable wavefunction %s - skipping uncompression step", wf_path
            )
        else:
            logger.warning(
                "No usable wavefunction in %s - will attempt to uncompress", folder
            )
            extracted = True
            # run unstd and extract in the target folder so resulting files land there
            for file in os.listdir(folder):
                if file.endswith(".tar.zst") or file.endswith(".tgz"):
                    logger.info(f"Found compressed file: {file}")
                    zstd_file = file

                    # run unzstd with cwd=folder so outputs land directly in folder
                    try:
                        subprocess.run(
                            ["unzstd", "-f", zstd_file], cwd=folder, check=True
                        )
                        # remove the zstd file after successful extraction
                        os.remove(os.path.join(folder, zstd_file))
                    except Exception as e:
                        logger.error(f"Error running unzstd on {zstd_file}: {e}")

                    # untar resulting file (tar filename is zstd_file with .tar)
                    if zstd_file.endswith(".tar.zst"):
                        tar_file_name = zstd_file.replace(".tar.zst", ".tar")
                        tar_cmd = ["tar", "-xf", tar_file_name, "--directory", folder]
                        
                    else:
                        tar_file_name = zstd_file.replace(".tgz", ".tar")
                        tar_cmd = ["tar", "-xf", tar_file_name, "--directory", folder]

                    tar_file_out = tar_file_name
                    # extract tar in the folder
                    try:
                        subprocess.run(tar_cmd, cwd=folder, check=True)
                        # remove the tar file after successful extraction
                        os.remove(os.path.join(folder, tar_file_name))
                    except Exception as e:
                        logger.error(f"Error extracting tar {tar_file_name}: {e}")

                    # After extracting in-place (cwd=folder), expected files should be in folder
                    found_any = False
                    for file2 in os.listdir(folder):
                        if (
                            file2.startswith("orca.engrad")
                            or file2.startswith("orca.out")
                            or file2.startswith("orca.inp")
                            or file2.startswith("orca.property.inp")
                            or file2.startswith("orca.property.txt")
                            or file2.startswith("orca_stderr")
                        ):
                            logger.info(f"Found extracted file in folder: {file2}")
                            found_any = True
                    if not found_any:
                        logger.warning(
                            "No expected extracted files found in %s after extraction",
                            folder,
                        )

                if file.endswith(".gbw.zstd0"):
                    logger.info(f"Found compressed gbw file: {file}")
                    zstd_file = file
                    gbw_file = zstd_file.replace(".zstd0", "")
                    # run unzstd to produce gbw_file inside folder
                    try:
                        subprocess.run(
                            ["unzstd", "-o", gbw_file, "-f", zstd_file],
                            cwd=folder,
                            check=True,
                        )
                    except Exception as e:
                        logger.error(f"Error running unzstd for gbw {zstd_file}: {e}")

        # Legacy orca5.* files are only safe to drop once a canonical source
        # exists: orca.gbw (extracted just above) or a canonical wavefunction.
        # Dropping orca5.gbw without one would strip the sole wavefunction
        # source and brick downstream orca_2mkl/Multiwfn. This sweep runs on
        # every preprocess pass, not only when extraction ran, because a stale
        # orca5.wfn is exactly what used to stop extraction from running.
        canonical_gbw_path = os.path.join(folder, "orca.gbw")
        canonical_gbw_present = (
            os.path.isfile(canonical_gbw_path)
            and os.path.getsize(canonical_gbw_path) > 0
        )
        canonical_source_present = (
            canonical_gbw_present or _wavefunction_path(folder) is not None
        )
        # Intermediates are only swept on a pass that extracted. orca.tar.zst
        # is still the archive _extract_orca_out_from_archive reads later, so
        # a skip pass must leave it alone.
        always_intermediate = (
            [".tar", ".tar.zst", ".tgz", ".gbw.zstd0", ".zstd", ".npz"]
            if extracted
            else []
        )
        legacy_orca5 = ["orca5.gbw", "orca5.wfn", "orca5.wfx"]
        for file in os.listdir(folder):
            is_intermediate = any(file.endswith(ext) for ext in always_intermediate)
            if file.endswith(".gbw.zstd0") and not canonical_gbw_present:
                # extraction was attempted but produced no orca.gbw: keep the only source
                is_intermediate = False
            is_legacy_orca5 = file in legacy_orca5
            if is_intermediate or (is_legacy_orca5 and canonical_source_present):
                try:
                    os.remove(os.path.join(folder, file))
                    logger.info(f"Removed intermediate file: {file}")
                except Exception as e:
                    logger.error(f"Error removing intermediate file {file}: {e}")
            elif is_legacy_orca5 and not canonical_source_present:
                logger.warning(
                    "Keeping legacy %s -- no canonical orca.gbw or wavefunction in %s",
                    file,
                    folder,
                )

    if restart:
        # Check both locations: generator/ (previous completed run) and
        # job root (interrupted run before move_results_to_folder ran)
        gen_timings = os.path.join(folder, "generator", "timings.json")
        root_timings = os.path.join(folder, "timings.json")

        if os.path.exists(gen_timings) and os.path.getsize(gen_timings) > 0:
            timings_path = gen_timings
        elif os.path.exists(root_timings) and os.path.getsize(root_timings) > 0:
            timings_path = root_timings
        else:
            timings_path = None

        if timings_path is None:
            logger.warning("No timings file found - starting from scratch!")
            restart = False
        else:
            logger.info("Timings file found at %s - restarting.", timings_path)

    if enforce_poincare_hopf and parse_only:
        # nothing can rerun QTAIM, so a violation would fail validation on every pass
        logger.warning("--enforce_poincare_hopf has no effect with parse_only; ignored")
        enforce_poincare_hopf = False
    if ddec6 and parse_only:
        # nothing can run DDEC6, so requiring it would fail validation on every pass; an
        # existing current ddec6.json is still merged after the parse
        logger.warning("--ddec6 computes nothing with parse_only; not required in validation")
        ddec6 = False

    if (recheck_fuzzy or recheck_allalpha_qtaim or recheck_cp_labels or enforce_poincare_hopf or ddec6) \
            and not restart and not overwrite:
        # data presence drives the per-step skip; without restart every step
        # reruns. --overwrite asks for exactly that, so it is left alone. --ddec6 on a
        # finished folder fails validation only for its missing ddec6 entry.
        restart = True
        logger.info("recheck/ddec6: forcing restart so only invalidated or missing steps rerun")

    # check if output already exists
    if not overwrite:
        # if move_results:
        #    folder_check = os.path.join(folder, "generator")
        # else:
        folder_check = folder

        if check_results_exist(folder_check, move_results=move_results):
            print("Output already exists")
            try:
                tf_validation = validation_checks(
                    folder_check,
                    full_set=full_set,
                    verbose=False,
                    move_results=move_results,
                    logger=logger,
                    check_orca=check_orca,
                    check_bcp_count=check_bcp_count,
                    bcp_tolerance=bcp_tolerance,
                    require_qtaim_provenance=require_qtaim_provenance,
                    recheck_fuzzy=recheck_fuzzy,
                    charge_engine=charge_engine,
                    qtaim_engine=qtaim_engine,
                    ddec6=ddec6,
                    native_convert=native_convert,
                    recheck_allalpha_qtaim=recheck_allalpha_qtaim,
                    recheck_cp_labels=recheck_cp_labels,
                    enforce_poincare_hopf=enforce_poincare_hopf,
                )
            except Exception as e:
                logger.error(f"Error during validation checks: {e}")
                tf_validation = False

            # we might change level-of-analysis so only return if all requested analyses are present
            if tf_validation:
                logger.info("Output already exists and is valid - skipping analysis")
                if horton_python:
                    run_horton_analysis(
                        folder=folder,
                        horton_python=horton_python,
                        subprocess_env=subprocess_env,
                        logger=logger,
                    )
                logger.info("gbw_analysis completed in folder: {}".format(folder))
                logger.info("Validation status: {}".format(tf_validation))
                return tf_validation

            # attempt to reparse if output exists but validation failed
            else:
                # Check if orca.json is the ONLY missing piece - if so, just
                # run _run_orca_parse without parse_multiwfn (which would try
                # to read .txt files that may have been cleaned up already)
                try:
                    tf_without_orca = validation_checks(
                        folder_check,
                        full_set=full_set,
                        verbose=False,
                        move_results=move_results,
                        logger=logger,
                        check_orca=False,
                        check_bcp_count=check_bcp_count,
                        bcp_tolerance=bcp_tolerance,
                        require_qtaim_provenance=require_qtaim_provenance,
                        recheck_fuzzy=recheck_fuzzy,
                        charge_engine=charge_engine,
                        qtaim_engine=qtaim_engine,
                        ddec6=ddec6,
                        native_convert=native_convert,
                        recheck_allalpha_qtaim=recheck_allalpha_qtaim,
                        recheck_cp_labels=recheck_cp_labels,
                        enforce_poincare_hopf=enforce_poincare_hopf,
                    )
                except Exception:
                    tf_without_orca = False

                if tf_without_orca:
                    # Everything passes except orca - orca-only reparse
                    logger.info(
                        "Validation passes without orca check - running orca-only parse"
                    )
                    _run_orca_parse(folder, move_results, logger)
                    _merge_ddec6(folder, move_results, logger)
                    if horton_python:
                        run_horton_analysis(
                            folder=folder,
                            horton_python=horton_python,
                            subprocess_env=subprocess_env,
                            logger=logger,
                        )
                    if move_results:
                        move_results_to_folder(folder, logger=logger, clean=clean)
                    # Callers gate cleanup on this: the ALCF runner kept the
                    # copied gbw/tar.zst in every folder when this returned None
                    try:
                        tf_validation = validation_checks(
                            folder_check,
                            full_set=full_set,
                            verbose=False,
                            move_results=move_results,
                            logger=logger,
                            check_orca=check_orca,
                            check_bcp_count=check_bcp_count,
                            bcp_tolerance=bcp_tolerance,
                            require_qtaim_provenance=require_qtaim_provenance,
                            recheck_fuzzy=recheck_fuzzy,
                            charge_engine=charge_engine,
                            qtaim_engine=qtaim_engine,
                            ddec6=ddec6,
                            native_convert=native_convert,
                            recheck_allalpha_qtaim=recheck_allalpha_qtaim,
                            recheck_cp_labels=recheck_cp_labels,
                            enforce_poincare_hopf=enforce_poincare_hopf,
                        )
                    except Exception as e:
                        logger.error(f"Error validating orca-only parse: {e}")
                        tf_validation = False
                    # Clean up orca.out after a validated orca-only parse (28-114 MB);
                    # a failed parse keeps it for the retry
                    if clean and tf_validation:
                        from qtaim_gen.source.core.parse_orca import find_orca_output_file
                        orca_out_path = find_orca_output_file(folder)
                        if orca_out_path is not None:
                            try:
                                os.remove(orca_out_path)
                                logger.info("Deleted %s after orca-only parse", orca_out_path)
                            except OSError as e:
                                logger.warning("Could not delete %s: %s", orca_out_path, e)
                        clean_jobs(
                            folder,
                            separate=separate,
                            logger=logger,
                            full_set=full_set,
                            move_results=move_results,
                        )
                    logger.info(
                        "gbw_analysis completed (orca-only) in folder: %s, validation: %s",
                        folder, tf_validation,
                    )
                    return tf_validation

                try:
                    logger.warning(
                        "Output exists but validation failed - attempting to reparse before re-running analysis"
                    )
                    parse_multiwfn(
                        folder,
                        separate=separate,
                        debug=debug,
                        logger=logger,
                        full_set=full_set,
                        # leftover Multiwfn .out files must not fill engine routines
                        skip_routines=_skip_routines(folder, full_set, charge_engine),
                    )

                    # Also reparse ORCA output
                    _run_orca_parse(folder, move_results, logger)
                    _merge_ddec6(folder, move_results, logger)

                    if move_results:
                        move_results_to_folder(folder, logger=logger, clean=clean)

                    tf_validation = validation_checks(
                        folder_check,
                        full_set=full_set,
                        verbose=False,
                        move_results=move_results,
                        logger=logger,
                        check_orca=check_orca,
                        check_bcp_count=check_bcp_count,
                        bcp_tolerance=bcp_tolerance,
                        require_qtaim_provenance=require_qtaim_provenance,
                        recheck_fuzzy=recheck_fuzzy,
                        charge_engine=charge_engine,
                        qtaim_engine=qtaim_engine,
                        ddec6=ddec6,
                        native_convert=native_convert,
                        recheck_allalpha_qtaim=recheck_allalpha_qtaim,
                        recheck_cp_labels=recheck_cp_labels,
                        enforce_poincare_hopf=enforce_poincare_hopf,
                    )

                    if tf_validation:
                        logger.info(
                            "Reparsing successful on 2nd try - skipping analysis"
                        )
                        if horton_python:
                            run_horton_analysis(
                                folder=folder,
                                horton_python=horton_python,
                                subprocess_env=subprocess_env,
                                logger=logger,
                            )
                        logger.info(
                            "gbw_analysis completed in folder: {}".format(folder)
                        )
                        logger.info("Validation status: {}".format(tf_validation))
                        return tf_validation
                except Exception as e:
                    logger.error(f"Error during reparsing attempt: {e}")
                    logger.info("Proceeding to re-run full analysis.")

    write_settings_file(mem=mem, n_threads=n_threads, folder=folder)

    if not parse_only:
        print("... Creating jobs")
        escalate = (enforce_poincare_hopf and not exhaustive_qtaim
                    and _poincare_hopf_needs_escalation(folder, logger))
        # create jobs for conversion to wfn and multiwfn analysis
        create_jobs(
            folder=folder,
            multiwfn_cmd=multiwfn_cmd,
            orca_2mkl_cmd=orca_2mkl_cmd,
            separate=separate,
            debug=debug,
            logger=logger,
            full_set=full_set,
            patch_path=patch_path,
            wfx=wfx,
            exhaustive_qtaim=exhaustive_qtaim or escalate,
        )
        # run jobs
        run_jobs(
            folder=folder,
            separate=separate,
            orca_6=orca_6,
            restart=restart,
            debug=debug,
            logger=logger,
            prof_mem=prof_mem,
            full_set=full_set,
            move_results=move_results,
            clean_jobs_tf=clean,
            subprocess_env=subprocess_env,
            check_bcp_count=check_bcp_count,
            bcp_tolerance=bcp_tolerance,
            require_qtaim_provenance=require_qtaim_provenance,
            skip_routines=((_skip_routines(folder, full_set, charge_engine) or frozenset())
                           | (frozenset({"qtaim"}) if qtaim_engine else frozenset())) or None,
            recheck_allalpha_qtaim=recheck_allalpha_qtaim,
            recheck_cp_labels=recheck_cp_labels,
            enforce_poincare_hopf=enforce_poincare_hopf,
            native_convert=native_convert,
        )
        if not charge_engine:
            multiwfn_skips = _multiwfn_permanent_skips(folder, full_set)
            if multiwfn_skips:
                _record_skipped(folder, multiwfn_skips, logger)
        # after run_jobs: its convert step is what produces orca.wfx
        _run_engines(folder, n_threads=n_threads, logger=logger, restart=restart, full_set=full_set,
                     qtaim_engine=qtaim_engine, charge_engine=charge_engine,
                     engine_subprocess=engine_subprocess, ddec6=ddec6)

    print("... Parsing multiwfn output")
    # parse those jobs to jsons for 5 categories
    parse_multiwfn(
        folder, separate=separate, debug=debug, logger=logger, full_set=full_set,
        skip_routines=_skip_routines(folder, full_set, charge_engine),
    )

    # Parse ORCA output file (if present)
    _run_orca_parse(folder, move_results, logger)
    # with or without --ddec6: parse_multiwfn has just rewritten charge.json and
    # fuzzy_full.json, and a current ddec6.json from an earlier run must not drop out
    _merge_ddec6(folder, move_results, logger)

    # HORTON charge engine post-step (separate python env, see core/horton.py)
    if horton_python:
        run_horton_analysis(
            folder=folder,
            horton_python=horton_python,
            subprocess_env=subprocess_env,
            logger=logger,
        )

    # move all results to a results folder

    if move_results:
        move_results_to_folder(folder, logger=logger, clean=clean)

    tf_validation = validation_checks(
        folder,
        full_set=full_set,
        verbose=True,
        move_results=move_results,
        logger=logger,
        check_orca=check_orca,
        check_bcp_count=check_bcp_count,
        bcp_tolerance=bcp_tolerance,
        require_qtaim_provenance=require_qtaim_provenance,
        recheck_fuzzy=recheck_fuzzy,
        charge_engine=charge_engine,
        qtaim_engine=qtaim_engine,
        ddec6=ddec6,
        native_convert=native_convert,
        recheck_allalpha_qtaim=recheck_allalpha_qtaim,
        recheck_cp_labels=recheck_cp_labels,
        enforce_poincare_hopf=enforce_poincare_hopf,
    )

    # Optional repair pass: if validation failed and patch_timings is on,
    # recover missing timing keys from gbw_analysis.log (or stamp -1.0
    # placeholders). The patch repairs timings only, so validation runs
    # again: other failures (missing JSONs, n_atoms mismatch, an all-alpha
    # record) must remain failures, or cleanup deletes the gbw of a folder
    # that still needs a rerun.
    if not tf_validation and patch_timings:
        dft_dict = get_charge_spin_n_atoms_from_folder(
            folder, logger=logger, verbose=False
        )
        if not dft_dict:
            logger.warning(
                "patch_timings: could not read charge/spin/n_atoms; "
                "skipping spin keys"
            )
        spin_tf = bool(dft_dict and dft_dict.get("spin", 1) != 1)
        did_patch = patch_timings_from_log(
            folder,
            full_set=full_set,
            spin_tf=spin_tf,
            move_results=move_results,
            logger=logger,
        )
        if did_patch:
            # the patch only repairs timings; anything else that failed must still fail
            tf_validation = validation_checks(
                folder,
                full_set=full_set,
                verbose=False,
                move_results=move_results,
                logger=logger,
                check_orca=check_orca,
                check_bcp_count=check_bcp_count,
                bcp_tolerance=bcp_tolerance,
                require_qtaim_provenance=require_qtaim_provenance,
                recheck_fuzzy=recheck_fuzzy,
                recheck_allalpha_qtaim=recheck_allalpha_qtaim,
                recheck_cp_labels=recheck_cp_labels,
                enforce_poincare_hopf=enforce_poincare_hopf,
                charge_engine=charge_engine,
                qtaim_engine=qtaim_engine,
                ddec6=ddec6,
                native_convert=native_convert,
            )

    logger.info("gbw_analysis completed in folder: {}".format(folder))
    logger.info("Validation status: {}".format(tf_validation))
    # move log file to results folder

    # ONLY CLEAN IF VALIDATION PASSED
    if clean and tf_validation:
        logger.info("... Cleaning up")
        # Delete orca.out after validated parse (28-114 MB files)
        from qtaim_gen.source.core.parse_orca import find_orca_output_file
        orca_out_path = find_orca_output_file(folder)
        if orca_out_path is not None:
            try:
                os.remove(orca_out_path)
                logger.info("Deleted %s after validated parse", orca_out_path)
            except OSError as e:
                logger.warning("Could not delete %s: %s", orca_out_path, e)
        clean_jobs(
            folder,
            separate=separate,
            logger=logger,
            full_set=full_set,
            move_results=move_results,
        )

    return tf_validation
