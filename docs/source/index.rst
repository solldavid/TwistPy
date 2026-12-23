:html_theme.sidebar_secondary.remove: true

.. TwistPy documentation master file, created by David Sollberger

.. role:: tp-initial

:tp-initial:`T`\ oolbox for :tp-initial:`W`\ avefield :tp-initial:`I`\ nertial :tp-initial:`S`\ ensing :tp-initial:`T`\ echniques
=================================================================================================================================

.. container:: tp-hero

    TwistPy is an open-source Python package for seismic data processing. It
    includes routines for single-station polarization analysis and filtering,
    as well as array processing tools, with a special focus on rotational
    seismic data and spatial wavefield gradients.

    .. button-ref:: installation
        :ref-type: doc
        :color: primary
        :class: tp-button

        Get started

    .. button-ref:: examples/index
        :ref-type: doc
        :color: primary
        :outline:
        :class: tp-button

        See the tutorials

.. image:: _static/logo_mark.svg
    :alt: TwistPy logo
    :class: only-light tp-hero-logo no-scaled-link

.. image:: _static/logo_mark_dark.svg
    :alt: TwistPy logo
    :class: only-dark tp-hero-logo no-scaled-link

.. rubric:: What you can do with TwistPy
    :heading-level: 2

.. grid:: 1 2 2 4
    :gutter: 3
    :class-container: tp-cards

    .. grid-item-card:: 3-C polarization
        :img-top: examples/images/sphx_glr_marsquake_001.png
        :class-img-top: tp-crop
        :img-alt: Time-frequency polarization analysis of a marsquake
        :link: examples/marsquake
        :link-type: doc

        Analyze and filter three-component data in the time or time-frequency
        domain.

    .. grid-item-card:: 6-C polarization
        :img-top: examples/images/sphx_glr_six_component_wave_parameter_estimation_001.png
        :img-alt: Six-component seismogram with different wave types
        :link: examples/six_component_wave_parameter_estimation
        :link-type: doc

        Combine translations and rotations to estimate wave parameters with a
        single station.

    .. grid-item-card:: Wave type fingerprinting
        :img-top: examples/images/sphx_glr_ml_wave_type_estimation_005.png
        :img-alt: Classification of the wave type
        :link: examples/ml_wave_type_estimation
        :link-type: doc

        Classify P, SV, SH, Love, and Rayleigh waves with machine learning.

    .. grid-item-card:: Surface wave dispersion
        :img-top: examples/images/sphx_glr_dispersion_001.png
        :class-img-top: tp-crop
        :img-alt: Dispersion curves of Love and Rayleigh waves
        :link: examples/dispersion
        :link-type: doc

        Obtain Love and Rayleigh wave dispersion and the Rayleigh wave
        ellipticity from a single 6-C station.

    .. grid-item-card:: Array beamforming
        :img-top: examples/images/sphx_glr_graefenberg_array_004.png
        :img-alt: Beam power of surface waves at the Gräfenberg array
        :link: examples/graefenberg_array
        :link-type: doc

        Separate wave types with 3-C, 6-C, and hybrid arrays using Bartlett,
        MVDR, or MUSIC.

    .. grid-item-card:: Source localization
        :img-top: examples/images/sphx_glr_source_localization_003.png
        :img-alt: Beam power at potential source locations
        :link: examples/source_localization
        :link-type: doc

        Locate sources close to an array by beamforming with spherical waves.

    .. grid-item-card:: Tilt correction
        :img-top: examples/images/sphx_glr_tilt_001.png
        :class-img-top: tp-crop
        :img-alt: Seismogram before and after the tilt correction
        :link: examples/tilt
        :link-type: doc

        Remove dynamic tilt from seismometer data with direct rotation
        measurements.

    .. grid-item-card:: S-transform
        :img-top: examples/images/sphx_glr_stransform_001.png
        :class-img-top: tp-crop
        :img-alt: S-transform of a signal
        :link: examples/stransform
        :link-type: doc

        Compute the forward and inverse S-transform (Stockwell transform).

.. rubric:: Get started
    :heading-level: 2

.. grid:: 1 1 2 2
    :gutter: 4

    .. grid-item::

        Install TwistPy with Python 3.14 or newer:

        .. code-block:: bash

            pip install twistpy

        If you do not have Python 3.14 yet, the :doc:`installation instructions
        <installation>` explain how to set up an environment with conda, uv, or
        Python from python.org.

    .. grid-item::

        Good places to continue:

        - :doc:`Data conventions <conventions>`: units, axes, and signs that
          your data needs to follow
        - :doc:`Tutorials <examples/index>`: complete examples with synthetic
          and real data
        - :doc:`API reference <api/index>`: all classes and functions
        - :doc:`Publications <references>`: the methods behind TwistPy and how
          to cite it

.. toctree::
    :hidden:
    :maxdepth: 2

    Installation <installation>
    Data conventions <conventions>
    Tutorials <examples/index>
    API reference <api/index>
    Publications <references>
    contributing
    contributors
    contact
    acknowledgments
