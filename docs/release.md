# Release checklist

## GitHub

- [ ] Confirm the destination owner and repository name. Check that the selected
      remote is empty before the first push. Keep the research repository separate.
- [ ] Confirm the author list and attribution in `CITATION.cff`, `LICENSE` and
      `pyproject.toml`, and check redistribution terms for included study material.
- [ ] Set the software release version in `pyproject.toml`. Record the same
      version, release date and public repository URL in
      `CITATION.cff`. Update the manuscript's abstract and data availability links.
- [ ] From a fresh clone, follow the [reproduction guide](reproducibility.md).
      Run the live *FTL* tests with ViennaRNA and compare all four figures.
- [ ] Publish the approved source tree and verify the hosted checks. Record the
      commit used for the paper.

## Zenodo

- [ ] Connect the published GitHub repository to Zenodo before creating the
      GitHub release if using automatic archival. Alternatively, prepare a
      source archive from the approved commit.
- [ ] Verify that the archive includes the five networks and their metadata,
      the benchmark inputs, example, tests, figure sources and reference PDFs.
      The Python wheel alone contains only the scorer and weights.
- [ ] Record the release tag and commit, author identifiers, license and related
      manuscript. Describe the data omitted from the source distribution and
      any separate deposits. Verify the archive contents before publication.
- [ ] After publication, record the version-specific DOI in the manuscript and
      software citation metadata.
