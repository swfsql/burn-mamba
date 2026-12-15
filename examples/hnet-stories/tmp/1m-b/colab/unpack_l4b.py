import tarfile
dst = "/shared/projects/burn-mamba/examples/hnet-stories/tmp/1m-b"
with tarfile.open("/tmp/l4b_export.tar.gz", "r:gz") as tf:
    tf.extractall(dst)
    print("extracted", len(tf.getnames()), "files into", dst)
