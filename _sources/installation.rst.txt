Installation Instructions
-------------------------

TwistPy requires **Python 3.14 or newer**. You do not need to replace the
Python version of your operating system: we recommend to install TwistPy in a
separate environment, which has its own version of Python and does not affect
other packages.

Install TwistPy
===============

There are several ways to set up an environment. If you are not sure which one
to use, choose conda. It works on all common systems and installs Python 3.14
for you.

.. tab-set::

    .. tab-item:: conda

        Install `Miniforge <https://conda-forge.org/download/>`_, unless you
        already have a conda installation (e.g., Miniconda or Anaconda). Then
        create an environment with Python 3.14 and ObsPy, and install TwistPy
        from the Python Package Index (PyPI):

        .. code-block:: bash

            conda create -n twistpy -c conda-forge python=3.14 pip obspy
            conda activate twistpy
            pip install twistpy

    .. tab-item:: uv

        `uv <https://docs.astral.sh/uv/getting-started/installation/>`_ is a
        fast alternative to conda and pip. It downloads Python 3.14 if you do
        not have it yet:

        .. code-block:: bash

            uv venv --python 3.14 twistpy-env
            source twistpy-env/bin/activate
            uv pip install twistpy

        On Windows, activate the environment with
        ``twistpy-env\Scripts\activate`` instead.

    .. tab-item:: Python from python.org

        Install Python 3.14 from
        `python.org <https://www.python.org/downloads/>`_. Then create a
        virtual environment:

        .. code-block:: bash

            python3.14 -m venv twistpy-env
            source twistpy-env/bin/activate
            pip install twistpy

        On Windows, use the following commands instead:

        .. code-block:: bat

            py -3.14 -m venv twistpy-env
            twistpy-env\Scripts\activate
            pip install twistpy

.. note::
    Use conda on Macs with an Intel processor and on Linux computers with an
    ARM processor. ObsPy does not provide ready-to-use packages for them on
    PyPI, so the other options need a compiler.

Activate the environment each time before you use TwistPy, and for all the
following steps on this page. To check the installation, run:

.. code-block:: bash

    python -c "import sys, twistpy.polarization; print(sys.version)"

An existing environment with an older version of Python cannot be used. Create
a new one as described above. You can keep the old environment, as long as the
new one has a different name.

Update TwistPy
==============

To update TwistPy to the latest release, run:

.. code-block:: bash

    pip install --upgrade twistpy

If you use uv, replace ``pip`` with ``uv pip`` here and in all other commands
on this page.

.. note::
    Machine learning models that you train with TwistPy are saved in the folder
    ``.twistpy/models`` in your home directory. Set the environment variable
    ``TWISTPY_MODEL_DIRECTORY`` to use a different folder. Older versions saved
    them in the folder of the package. These models are not used anymore and
    are trained again when needed.

Run the tutorials
=================

The example data of the tutorials is not part of the package. To run the
tutorials that use it, clone the repository and start them from the folder
``examples``:

.. code-block:: bash

    git clone --depth 1 https://github.com/solldavid/TwistPy.git
    cd TwistPy/examples
    python dispersion.py

Install the development version
===============================

To use the latest changes that are not released yet, or to change the code
yourself, install TwistPy from the repository:

.. code-block:: bash

    git clone https://github.com/solldavid/TwistPy.git
    cd TwistPy
    pip install -e .

To update it, change to the `TwistPy` directory and run:

.. code-block:: bash

    git pull
    pip install -e .

If ``git pull`` does not work for some reason (e.g., because you changed files
in the repository), you can reset the repository:

.. code-block:: bash

    git fetch origin main
    git reset --hard origin/main

.. warning:: This deletes all your local changes!
