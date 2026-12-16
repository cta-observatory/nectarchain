# nectarchain - A Docker image for nectarchain
#
# Built from miniforge, with a special conda environment containing nectarchain
# (same base image and layout as the `Singularity` recipe in this repository).
#
# Build (from the repository root, the directory holding this Dockerfile):
#     docker build -t nectarchain .
#
# Run an instance of this image with:
#     docker run -it --rm nectarchain
#
# Notes:
#   - As in the recipe (`%files: . /opt/cta/nectarchain`), the whole repository
#     is copied into the image. setuptools_scm derives the package version from
#     the `.git` directory during `pip install -e .`, so `.git` must stay part
#     of the build context (don't exclude it in a `.dockerignore`).

# Same base image as the Singularity recipe (`From: condaforge/miniforge3`)
FROM condaforge/miniforge3

# Singularity's `%post` runs under /bin/sh (dash); Docker lets us switch to bash
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ---------------------------------------------------------------------------
# %environment section
# ---------------------------------------------------------------------------
ENV MAMBA_ROOT_PREFIX=/opt/conda \
    DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC

# Make the `nectarchain` conda environment the default for every command run in
# the container (equivalent to `mamba activate nectarchain`, plus the
# `/.singularity_bash` initialisation below).
ENV CONDA_PREFIX=/opt/conda/envs/nectarchain \
    CONDA_DEFAULT_ENV=nectarchain \
    PATH=/opt/conda/envs/nectarchain/bin:/opt/conda/bin:${PATH}

# ---------------------------------------------------------------------------
# %setup + %files section
# ---------------------------------------------------------------------------
# `%setup: mkdir -p ${SINGULARITY_ROOTFS}/opt/cta/nectarchain`
# `%files: . /opt/cta/nectarchain`
COPY . /opt/cta/nectarchain
WORKDIR /opt/cta/nectarchain

# ---------------------------------------------------------------------------
# %post section
# ---------------------------------------------------------------------------

# System dependencies for Qt
# cf. https://serverfault.com/a/992421
# (gnupg added so that `apt-key` can import the EGI key below)
RUN apt-get -y update \
 && apt-get -y install \
        gnupg \
        software-properties-common curl \
        freeglut3-dev xvfb \
        libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-xinerama0 libxcb-xinput0 \
        libxcb-xfixes0 libxcb-shape0 libglib2.0-0 libgl1-mesa-dev

# CTA EGI CA certificates
RUN curl -L https://repository.egi.eu/sw/production/cas/1/current/GPG-KEY-EUGridPMA-RPM-3 | apt-key add - \
 && echo "deb https://repository.egi.eu/sw/production/cas/1/current egi-igtf core" | tee /etc/apt/sources.list.d/egi.list \
 && apt-get -y -o Acquire::AllowInsecureRepositories=true -o Acquire::AllowDowngradeToInsecureRepositories=true update \
 && (apt-get -y -o APT::Get::AllowUnauthenticated=true install ca-policy-egi-core || apt-get -y install -f)

# Create the `nectarchain` conda environment
RUN source /opt/conda/etc/profile.d/mamba.sh \
 && mamba env create --quiet -y \
        --file /opt/cta/nectarchain/environment.yml \
        --prefix /opt/conda/envs/nectarchain

# Install nectarchain itself (editable, as in the recipe)
#
# Note: use `mamba activate`, not `conda activate`. Each RUN layer is a fresh,
# non-interactive shell; `conda activate` additionally needs shell-init state
# that only `conda init` persists, so it fails with "Run 'conda init' before
# 'conda activate'". The `mamba` shell function installed by mamba.sh is
# self-contained and works in any shell, exactly as in the recipe's `%post`
# (which otherwise runs all commands in a single remaining shell).
RUN source /opt/conda/etc/profile.d/mamba.sh \
 && mamba activate nectarchain \
 && pip install -e .

# Optionally install and configure DIRAC
RUN source /opt/conda/etc/profile.d/mamba.sh \
 && mamba activate nectarchain \
 && mamba install --quiet -y -c conda-forge "dirac-grid=8" \
 && mamba env config vars set \
        X509_CERT_DIR=${CONDA_PREFIX}/etc/grid-security/certificates \
        X509_VOMS_DIR=${CONDA_PREFIX}/etc/grid-security/vomsdir \
        X509_VOMSES=${CONDA_PREFIX}/etc/grid-security/vomses \
 && mamba deactivate \
 && mamba activate nectarchain \
 && pip install "CTADIRAC<3" \
 && mamba clean --quiet -y --all

# Since there is no proxy available at build time, manually configure the
# CTADIRAC client (same configuration as in the Singularity recipe)
RUN cat <<EOF > ${CONDA_PREFIX}/etc/dirac.cfg
DIRAC
{
  Setup = CTA
  Configuration
  {
    Servers = dips://dcta-servers03.pic.es:9135/Configuration/Server
    Servers += dips://dcta-agents03.pic.es:9135/Configuration/Server
    Servers += dips://ctadirac-01.cscs.cta-observatory.org:9135/Configuration/Server
    Servers += dips://ctadirac-02.cscs.cta-observatory.org:9135/Configuration/Server
    Servers += dips://ctadirac-03.cscs.cta-observatory.org:9135/Configuration/Server
    Servers += dips://ctadirac-04.cscs.cta-observatory.org:9135/Configuration/Server
    Servers += dips://ctadirac-05.cscs.cta-observatory.org:9135/Configuration/Server
    Servers += dips://cta-dirac.zeuthen.desy.de:9135/Configuration/Server
  }
  Security
  {
    UseServerCertificate = no
  }
}
LocalInstallation
{
  Setup = CTA
  ConfigurationServer = dips://dcta-servers03.pic.es:9135/Configuration/Server
  ConfigurationServer += dips://dcta-agents03.pic.es:9135/Configuration/Server
  ConfigurationServer += dips://ctadirac-01.cscs.cta-observatory.org:9135/Configuration/Server
  ConfigurationServer += dips://ctadirac-02.cscs.cta-observatory.org:9135/Configuration/Server
  ConfigurationServer += dips://ctadirac-03.cscs.cta-observatory.org:9135/Configuration/Server
  ConfigurationServer += dips://ctadirac-04.cscs.cta-observatory.org:9135/Configuration/Server
  ConfigurationServer += dips://ctadirac-05.cscs.cta-observatory.org:9135/Configuration/Server
  ConfigurationServer += dips://cta-dirac.zeuthen.desy.de:9135/Configuration/Server
  SkipCAChecks = True
}
EOF

RUN mkdir -p ${CONDA_PREFIX}/etc/grid-security/vomses \
 && cat <<EOF > ${CONDA_PREFIX}/etc/grid-security/vomses/ctao
"ctao" "voms-ctao.cloud.cnaf.infn.it" "15007" "/DC=org/DC=terena/DC=tcs/C=IT/L=Roma/O=Istituto Nazionale di Fisica Nucleare/CN=voms-ctao.cloud.cnaf.infn.it" "ctao" "24"
EOF

RUN mkdir -p ${CONDA_PREFIX}/etc/grid-security/vomsdir/ctao \
 && cat <<EOF > ${CONDA_PREFIX}/etc/grid-security/vomsdir/ctao/voms-ctao.cloud.cnaf.infn.it.lsc
/DC=org/DC=terena/DC=tcs/C=IT/L=Roma/O=Istituto Nazionale di Fisica Nucleare/CN=voms-ctao.cloud.cnaf.infn.it
/C=GR/O=Hellenic Academic and Research Institutions CA/CN=GEANT TLS RSA 1
EOF

RUN ln -s /etc/grid-security/certificates ${CONDA_PREFIX}/etc/grid-security/.

# Same shell initialisation as the Singularity recipe (see its `%environment`)
RUN echo "## Activate nectarchain environment" >> /.singularity_bash \
 && echo "source /opt/conda/etc/profile.d/conda.sh" >> /.singularity_bash \
 && echo "source /opt/conda/etc/profile.d/mamba.sh" >> /.singularity_bash \
 && echo "conda activate nectarchain" >> /.singularity_bash

# ---------------------------------------------------------------------------
# %runscript / %startscript section
# ---------------------------------------------------------------------------
# Default command: interactive bash in the nectarchain environment (mirrors
# the recipe's `exec /bin/bash --noprofile --init-file /.singularity_bash`).
# Any other command (`docker run nectarchain python ...`) works too, because
# the nectarchain env is already first on PATH via the ENV above.
CMD ["/bin/bash", "--noprofile", "--init-file", "/.singularity_bash", "-i"]
