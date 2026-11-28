Command line
============

Every command mirrors a piece of the Python API, so a protocol can be run from
a shell script or a workflow manager without writing Python.

.. code-block:: sh

   ctkit datasets
   ctkit download tcga-kirc --out data/raw --limit 20
   ctkit process data/raw --out data/processed --dataset tcga-kirc
   ctkit filter data/raw --report qc.csv
   ctkit radiomics data/processed --out features.csv
   ctkit info data/processed/TCGA-KN-8424/imaging.nii.gz

.. argparse::
   :module: ctkit.cli
   :func: _build_parser
   :prog: ctkit
   :nodescription:
   :noepilog:
