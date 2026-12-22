.. _conventions:

Data conventions
================

TwistPy follows the usual convention in seismology: the vertical axis points
**upwards**, and rotations are **right-handed**. This corresponds to the
definition of the channel codes Z, N, and E, and of the code J for rotation
rate sensors, in the `FDSN Source Identifiers
<https://docs.fdsn.org/projects/source-identifiers/en/latest/channel-codes.html>`_.

.. warning:: **The sign convention changed in TwistPy 0.1.0.**

    Versions before 0.1.0 expected ``traZ``, ``rotN``, and ``rotE`` with the
    opposite sign. If you use data or scripts that were prepared for an earlier
    version:

    - Reverse the sign of these three components::

        for trace in (traZ, rotN, rotE):
            trace.data = -trace.data

    - Delete and retrain all support vector machines, since they were trained
      with the previous signs. An existing model is **not** replaced if you
      train a model with the same name.

    Without these changes, TwistPy does not raise an error, but the wave types
    and wave parameters are wrong. The definition of the estimated wave
    parameters did not change.

Components
----------

.. list-table::
    :header-rows: 1
    :widths: 15 25 60

    * - Component
      - Quantity
      - Positive direction
    * - ``traN``
      - Ground acceleration
      - North
    * - ``traE``
      - Ground acceleration
      - East
    * - ``traZ``
      - Ground acceleration
      - Up
    * - ``rotN``
      - Rotation rate
      - Right-handed around the North axis (the upper side moves East)
    * - ``rotE``
      - Rotation rate
      - Right-handed around the East axis (the northern side moves up)
    * - ``rotZ``
      - Rotation rate
      - Right-handed around the vertical axis (counter-clockwise if seen from
        above)

The rotation rate is half the curl of the ground velocity. With the axes East,
North, and Up, which form a right-handed coordinate system, the components are:

.. math::

    \dot{\omega}_N &= \frac{1}{2}\left(\frac{\partial v_E}{\partial z}
        - \frac{\partial v_Z}{\partial x_E}\right)

    \dot{\omega}_E &= \frac{1}{2}\left(\frac{\partial v_Z}{\partial x_N}
        - \frac{\partial v_N}{\partial z}\right)

    \dot{\omega}_Z &= \frac{1}{2}\left(\frac{\partial v_N}{\partial x_E}
        - \frac{\partial v_E}{\partial x_N}\right)

Three-component tools use the same axes (N, E, Z).

.. warning:: Wrong signs do not lead to an error, but to wrong wave types and
    propagation directions. Only the relative signs matter: the results do not
    change if the sign of all six components is reversed.

Units
-----

Six-component analysis compares translations to rotations, which therefore
need to have the same order of the time derivative. Use ground acceleration in
m/s\ :sup:`2` together with the rotation rate in rad/s. Ground velocity in m/s
together with the rotation angle in rad is equivalent. Differentiate recordings
of the ground velocity if the rotational sensor records the rotation rate.

The translations additionally need to be divided by a scaling velocity in m/s,
which has to be passed to TwistPy as ``scaling_velocity``.

Angles
------

.. list-table::
    :header-rows: 1
    :widths: 15 85

    * - Parameter
      - Definition
    * - ``phi``
      - Azimuth of the direction **into which the wave propagates** in degrees,
        clockwise from North. Add 180 degrees to obtain the back-azimuth, which
        points to the source.
    * - ``theta``
      - Inclination of the wave in degrees. An upgoing wave with vertical
        incidence has an inclination of 0 degrees.
    * - ``xi``
      - Ellipticity angle of Rayleigh waves in degrees. The motion is vertical
        at 0 degrees and horizontal at -90 and 90 degrees. It is retrograde for
        negative and prograde for positive angles.

Beamforming uses the same axes: the station coordinates are given as North,
East, and Up. Beamforming with several components per station additionally uses
the conventions for the components and angles on this page.

Converting data
---------------

Data with other axes can be converted by changing signs. If the vertical axis
points downwards, and the rotations are right-handed around the North, East,
and Down axes, reverse the sign of both vertical components::

    for trace in (traZ, rotZ):
        trace.data = -trace.data
