"""Find a dataset by bare name under a ``datasets/`` root.

Layout (repo ``datasets/README.md``)::

    <datasets_root>/<category>/<name>/{train,val,test}/<sample>.zarr
    category = fisbe | synthetic | flylight

Dataset names are unique across categories, so configs and sample IDs carry only
``<name>`` (``data/train_datasets``, ``{dataset}/{stem}``). This is the Python twin of
``sbatch/datasets.sh`` (``dataset_dir <name>``). A STAGE_DATA job copies the same
``<category>/<name>/`` tree to ``$SLURM_TMPDIR/ppp_data`` and passes that as the root.

Only the standard library is imported, so host-side tools can load this file too.
"""
import os

CATEGORIES = ("fisbe", "synthetic", "flylight")
# Rebuildable tool-formatted copies; PPP foreground-point CSVs live in <root>/derived/fg_points/<name>/.
DERIVED = "derived"

_HERE = os.path.dirname(os.path.abspath(__file__))
# flylight/ -> experiments/ -> PatchPerPix-novabro/ -> repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
DEFAULT_DATASETS_ROOT = os.path.join(REPO_ROOT, "datasets")


def datasets_root(data=None):
    """``data/datasets_root``, else the repo's ``datasets/``.

    ``data`` is the ``[data]`` section (or a flat config holding its keys). A config
    written before 2026-12-01 has only ``fisbe_root = <repo>/fisbe``; that maps to
    the sibling ``<repo>/datasets``.
    """
    data = data or {}
    if "data" in data and isinstance(data["data"], dict):
        data = data["data"]
    root = data.get("datasets_root")
    if root:
        return str(root)
    legacy = data.get("fisbe_root")
    if legacy:
        legacy = os.path.normpath(str(legacy))
        if os.path.basename(legacy) == "fisbe":
            return os.path.join(os.path.dirname(legacy), "datasets")
        raise ValueError(
            "data/fisbe_root=%s is a pre-2026-12-01 flat root; set data/datasets_root "
            "(a dir holding %s/<name>/) instead" % (legacy, "|".join(CATEGORIES)))
    return DEFAULT_DATASETS_ROOT


def find_dataset_dir(root, name):
    """Absolute ``<root>/<category>/<name>``, or None when no category holds it.

    Raises ValueError for a name with a ``/`` or one found in several categories.
    """
    if not name or "/" in name or name in (".", ".."):
        raise ValueError("bad dataset name %r (want a bare name)" % (name,))
    hits = [os.path.join(root, c, name) for c in CATEGORIES
            if os.path.isdir(os.path.join(root, c, name))]
    if len(hits) > 1:
        raise ValueError("dataset %r found in several categories: %s" % (name, hits))
    return hits[0] if hits else None


def dataset_dir(root, name):
    """Like :func:`find_dataset_dir` but raises FileNotFoundError when it is missing."""
    d = find_dataset_dir(root, name)
    if d is None:
        raise FileNotFoundError(
            "no dataset %r under %s/{%s}" % (name, root, ",".join(CATEGORIES)))
    return d


def dataset_split_dir(root, name, split):
    """``<root>/<category>/<name>/<split>``. When no category holds ``name``, a path
    under ``<root>/<missing>/`` so the caller's own isdir check fails with a readable path."""
    d = find_dataset_dir(root, name)
    if d is None:
        d = os.path.join(root, "<missing>", name)
    return os.path.join(d, split)


def dataset_category(root, name):
    """Category dir name (``fisbe``/``synthetic``/``flylight``) holding ``name``."""
    return os.path.basename(os.path.dirname(dataset_dir(root, name)))


def fg_points_dir(root=None):
    """Default ``fg_csv_folder``: ``<root>/derived/fg_points``."""
    return os.path.join(root or DEFAULT_DATASETS_ROOT, DERIVED, "fg_points")
