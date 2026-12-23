# Copyright (C) 2022 The TwistPy Developers
"""Configuration file for the Sphinx documentation builder.

This file only contains a selection of the most common options. For a full
list see the documentation:
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

import datetime as dt
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

from sphinx_gallery.sorting import ExampleTitleSortKey

if TYPE_CHECKING:
    from sphinx.application import Sphinx

# -- Path setup --------------------------------------------------------------
# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

extensions = [
    # 'sphinx.ext.napoleon',
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "sphinx.ext.viewcode",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "matplotlib.sphinxext.plot_directive",
    "numpydoc",
    "nbsphinx",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_gallery.gen_gallery",
    "sphinx_sitemap",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "obspy": ("https://docs.obspy.org/", None),
}

source_suffix = ".rst"
# The encoding of source files.
master_doc = "index"
html_baseurl = "https://twistpy.org/"
sitemap_url_scheme = "{link}"
# Always show the source code that generates a plot
plot_include_source = True
plot_formats = ["png"]

## Generate autodoc stubs with summaries from code
autosummary_generate = True

## Include Python objects as they appear in source files
autodoc_member_order = "bysource"

sphinx_gallery_conf = {
    # path to your examples scripts
    "examples_dirs": [
        "../../examples",
    ],
    # path where to save gallery generated examples
    "gallery_dirs": ["examples"],
    "filename_pattern": r"\.py",
    "ignore_pattern": "_init_/",
    # Remove the "Download all examples" button from the top level gallery
    "download_all_examples": False,
    # Sort gallery example by file name instead of number of lines (default)
    "within_subsection_order": ExampleTitleSortKey,
    # directory where function granular galleries are stored
    "backreferences_dir": "api/generated/backreferences",
    # Modules for which function level galleries are created.
    "doc_module": "twistpy",
    # Insert links to documentation of objects in the examples
    "reference_url": {"twistpy": None},
    "first_notebook_cell": ("%matplotlib inline"),
    "run_stale_examples": False,
    "inspect_global_variables": False,
}

## Default flags used by autodoc directives
autodoc_default_flags = ["members"]

numpydoc_show_class_members = False
numpydoc_show_inherited_class_members = True
numpydoc_class_members_toctree = True
numpydoc_attributes_as_param_list = True

html_theme_options = {
    "logo": {
        "text": "TwistPy",
        "image_light": "_static/logo_mark.svg",
        "image_dark": "_static/logo_mark_dark.svg",
        "alt_text": "TwistPy - Home",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/solldavid/TwistPy",
            "icon": "fa-brands fa-github",
        },
    ],
    # All other pages are available in the menu "More"
    "header_links_before_dropdown": 5,
    "navbar_align": "left",
    "navigation_with_keys": False,
    "show_toc_level": 2,
    "pygments_light_style": "tango",
    "pygments_dark_style": "github-dark",
    "footer_start": ["copyright"],
    "footer_end": ["last-updated"],
}

# The landing page and the pages without any subpages have no navigation bar on
# the left side
html_sidebars = {
    page: []
    for page in (
        "index",
        "installation",
        "conventions",
        "references",
        "contributing",
        "contributors",
        "contact",
        "acknowledgments",
    )
}

# Do not copy the prompt and the output of code blocks
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- Project information -----------------------------------------------------
year = dt.datetime.now(tz=dt.UTC).year
project = "TwistPy"
author = "The TwistPy Developers"
copyright = f"{year}, {author}"  # noqa: A001

# The full version, including alpha/beta/rc tags
with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as f:
    release = tomllib.load(f)["project"]["version"]

html_last_updated_fmt = "%b %d, %Y"
html_title = "TwistPy"
html_short_title = "TwistPy"
html_favicon = "_static/twistpy.ico"
html_extra_path = []
add_function_parentheses = False
html_show_sourcelink = False
html_show_sphinx = True
html_show_copyright = True

# If true, the current module name will be prepended to all description
# unit titles (such as .. function::).
add_module_names = False

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    # Rendered by Sphinx-Gallery, nbsphinx would run the examples again
    "examples/*.ipynb",
]

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "pydata_sphinx_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# Use the light or dark mode of the operating system by default
html_context = {"default_mode": "auto"}


# Load the custom CSS files (needs sphinx >= 1.6 for this to work)
def setup(app: Sphinx) -> None:
    """Add custom style sheets and disable the parser for notebooks."""
    app.add_css_file("style.css")
    app.registry.source_suffix.pop(".ipynb", None)
