Contributing
############

We happily welcome contributions of any kind! Please refer to the guide below on how to contribute.

Bug reports
===========

If you find any bugs, please report them at https://github.com/solldavid/TwistPy/issues.

When reporting a bug, please include the following information:

*  TwistPy version, Python version, operating system.
*  If this is a new bug that did not exist in previous versions, please state in which version it last worked.
*  If possible, provide a minimal example to reproduce the bug.

New feature suggestion
======================

Open an issue at https://github.com/solldavid/TwistPy/issues with tag *enhancement*.

*  Explain in detail what your new feature should include.
*  Keep the scope as narrow as possible, to make it easier to implement.

Add examples or improve documentation
=====================================

We are always happy to include new examples in the gallery and improve our documentation!

Adding new features: Step-by-step instructions for developers
=============================================================

1. Fork the repository.

2. If you have not done so already, install TwistPy and the development tools (``pre-commit``, ``pytest`` and ``ruff``):

.. code-block:: bash

   >> pip install -e . --group dev

3. Install pre-commit hooks. The repository comes with a pre-commit configuration to check and reformat the code with ``ruff`` before each commit.

.. code-block:: bash

   >> pre-commit install

4. Create a new branch for local development, based at the main branch:

.. code-block:: bash

   >> git checkout -b name-of-your-branch main

5. Now you can make your changes locally.

6. Add a test for your changes.

7. Make sure that all tests and checks pass:

.. code-block:: bash

   >> pytest
   >> ruff check .
   >> ruff format --check .

8. Add your name to the list of contributors in ``/docs/source/contributors.rst``.

9. Push to your fork.

.. code-block:: bash

   >> git add .
   >> git commit -m "Commit message"
   >> git push origin name-of-your-branch

Remember to add ``-u`` when pushing the branch for the first time.

10. Submit a pull request via the GitHub website.

Continuous Integration
======================

CI is implemented with GitHub Actions with workflows that are run upon each commit to the repository for testing and linting. The documentation is built by Read the Docs.

Releases
========

Releases are published on PyPI by a GitHub Actions workflow (``.github/workflows/release.yaml``). To publish a new version:

1. Increase the version number in ``pyproject.toml`` and merge the change into the main branch. A version number can only be used once on PyPI.
2. Optionally, start the workflow *TwistPy-release* by hand in the *Actions* tab. This builds and checks the package without publishing it.
3. Create a release on GitHub with a tag that consists of ``v`` and the version number, for example ``v0.1.0``. Describe the changes, especially the ones that require users to change their code.
4. Approve the workflow if this is required for the environment ``pypi``.

Style Guide
===========

1. We use a line length of 79 characters, including comments and docstrings.
2. All rules of ``ruff`` are enabled, see ``pyproject.toml`` for the few exceptions. If a rule cannot be followed, disable it for that line only (``# noqa: RULE``).
3. For better readability, docstrings need to be in `numpydoc <https://numpydoc.readthedocs.io/en/latest/format.html>`_ format. Please refer to the numpydoc style guide!
4. Use type hints whenever possible!
