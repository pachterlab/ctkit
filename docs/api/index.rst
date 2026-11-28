API reference
=============

Everything below is importable from the top-level ``ctkit`` namespace.

Core
----

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.RadiologyImage
   ctkit.Dataset
   ctkit.ProcessingConfig

Pipeline steps
--------------

Each takes a path, an array, a :class:`~ctkit.RadiologyImage`, a
:class:`~ctkit.Dataset`, or a directory of scans, and returns the same kind of
thing. Listed in the order they run.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.filter
   ctkit.orient
   ctkit.segment
   ctkit.clip
   ctkit.resample
   ctkit.select_slice
   ctkit.apply_mask
   ctkit.crop_to_content
   ctkit.standardize_size
   ctkit.normalize
   ctkit.process
   ctkit.save
   ctkit.radiomics

Quality control
---------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.check
   ctkit.QCCriteria
   ctkit.QCResult
   ctkit.check_volume
   ctkit.check_series_metadata

Data access
-----------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.download
   ctkit.download_series
   ctkit.download_supplementary
   ctkit.list_collections
   ctkit.list_datasets
   ctkit.get_dataset_info

Input and output
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.load_image
   ctkit.save_image
   ctkit.dicom_to_nifti

Metadata
--------

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.categorize_region
   ctkit.categorize_phase
   ctkit.annotate
   ctkit.summarize

Modules
-------

Lower-level building blocks.

.. autosummary::
   :toctree: generated
   :nosignatures:

   ctkit.features
   ctkit.segmentation
   ctkit.tcia
   ctkit.qc
   ctkit.io
   ctkit.metadata
