Installation Instructions
-------------------------

The `conda` Python distribution is recommended, but you can use any Python
distribution you see fit.

Set up an environment
=====================

1. Install `Miniconda <https://docs.conda.io/en/latest/miniconda.html>`_ for
   your operating system.
2. We recommend to create a new conda environment:

   .. code-block:: bash

       conda create -n twistpy python=3.14
       conda activate twistpy

Make sure that the `twistpy` environment is active when using TwistPy and for
all the following steps on this page.

.. note::
    TwistPy requires Python 3.14 or newer. If you still have an older
    installation, we recommend to first save your old environment
    (``conda create --name twistpy-old --clone twistpy``), then delete it
    (``conda remove --name twistpy --all``), and create a new one with Python
    3.14 as described above.

Install TwistPy
===============

Clone the repository and install TwistPy together with all of its
dependencies:

.. code-block:: bash

    git clone https://github.com/solldavid/TwistPy.git
    cd TwistPy
    pip install -e .

Update TwistPy
==============

To update TwistPy, please change to the `TwistPy` directory and run:

.. code-block:: bash

    git pull

If the dependencies of TwistPy changed, run the installation again:

.. code-block:: bash

    pip install -e .

If ``git pull`` does not work for some reason (e.g., because you changed files
in the repository), you can reset the repository:

.. code-block:: bash

    git fetch origin main
    git reset --hard origin/main

.. warning:: This deletes all your local changes!
