---
layout: docs
header: true
seotitle: Spark NLP - Advanced Settings
title: Spark NLP - Advanced Settings
permalink: /docs/en/advanced_settings
key: docs-install
modify_date: "2026-08-27"
show_nav: true
sidebar:
    nav: sparknlp
---

<div class="h3-box" markdown="1">

## SparkNLP Properties

You can change the following Spark NLP configurations via Spark Configuration:

{:.table-model-big}
| Property Name                                           | Default              | Meaning                                                                                                                                                                                                                                                                            |
|---------------------------------------------------------|----------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `spark.jsl.settings.pretrained.cache_folder`            | `~/cache_pretrained` | The location to download and extract pretrained `Models` and `Pipelines`. By default, it will be in User's Home directory under `cache_pretrained` directory                                                                                                                       |
| `spark.jsl.settings.pretrained.download_threads`        | `10`                 | Number of concurrent HTTP range requests used to download a pretrained `Model` or `Pipeline`, and the models index. An upper bound, not a target: every connection gets at least 4MB, so a 40MB object uses about 10 regardless. `1` restores the single-connection path           |
| `spark.jsl.settings.pretrained.download_progress`       | `auto`               | How download progress is reported. `bar` repaints one line with carriage returns, which only a terminal renders; `lines` prints one update per percent, which notebooks, CI logs and redirected output show; `off` disables it. `auto` uses `bar` on a terminal and `lines` everywhere else. In PySpark, Python makes that choice from its own output and draws the progress itself, since the JVM it starts never sees a terminal |
| `spark.jsl.settings.pretrained.s3_socket_timeout`       | `900000` (15 min)    | How long, in milliseconds, a download may wait for the next bytes on an already-open connection before failing. An inactivity timeout, **not** a cap on total download time: a slow but steady download never reaches it, as each byte resets the clock. `0` waits forever         |
| `spark.jsl.settings.storage.cluster_tmp_dir`            | `hadoop.tmp.dir`     | The location to use on a cluster for temporary files such as unpacking indexes for WordEmbeddings. By default, this location is the location of `hadoop.tmp.dir` set via Hadoop configuration for Apache Spark. It can be a local, HDFS, DBFS, S3, or GCS (`gs://`) path. See [S3 Integration](#s3-integration) and [GCS temporary storage](#gcs-temporary-storage) for cleanup requirements |
| `spark.jsl.settings.annotator.log_folder`               | `~/annotator_logs`   | The location to save logs from annotators during training such as `NerDLApproach`, `ClassifierDLApproach`, `SentimentDLApproach`, `MultiClassifierDLApproach`, etc. By default, it will be in User's Home directory under `annotator_logs` directory                               |
| `spark.jsl.settings.aws.credentials.access_key_id`      | `None`               | Your AWS access key to use your S3 bucket to store log files of training models or access tensorflow graphs used in `NerDLApproach`                                                                                                                                                |
| `spark.jsl.settings.aws.credentials.secret_access_key`  | `None`               | Your AWS secret access key to use your S3 bucket to store log files of training models or access tensorflow graphs used in `NerDLApproach`                                                                                                                                         |
| `spark.jsl.settings.aws.credentials.session_token`      | `None`               | Your AWS MFA session token to use your S3 bucket to store log files of training models or access tensorflow graphs used in `NerDLApproach`                                                                                                                                         |
| `spark.jsl.settings.aws.s3_bucket`                      | `None`               | Your AWS S3 bucket to store log files of training models or access tensorflow graphs used in `NerDLApproach`                                                                                                                                                                       |
| `spark.jsl.settings.aws.region`                         | `None`               | Your AWS region to use your S3 bucket to store log files of training models or access tensorflow graphs used in `NerDLApproach`                                                                                                                                                    |
| `spark.jsl.settings.onnx.gpuDeviceId`                   | `0`                  | Constructs CUDA execution provider options for the specified non-negative device id.                                                                                                                                                                                               |
| `spark.jsl.settings.onnx.intraOpNumThreads`             | `6`                  | Sets the size of the CPU thread pool used for executing a single graph, if executing on a CPU.                                                                                                                                                                                     |
| `spark.jsl.settings.onnx.optimizationLevel`             | `ALL_OPT`            | Sets the optimization level of this options object, overriding the old setting.                                                                                                                                                                                                    |
| `spark.jsl.settings.onnx.executionMode`                 | `SEQUENTIAL`         | Sets the execution mode of this options object, overriding the old setting.                                                                                                                                                                                                        |
| `spark.jsl.settings.onnx.cuda.preload.mode`              | `search`             | Controls failure-first ONNX CUDA native-dependency recovery: `off`, `search`, or `explicit`. Recovery runs only after a recognized CUDA-provider dependency-loading failure.                                                                                                       |
| `spark.jsl.settings.onnx.cuda.preload.paths`             | Empty                | In `search` mode, a platform path-separated list of trusted directories with highest precedence. In `explicit` mode, the complete ordered list of absolute CUDA library files required by the packaged ONNX Runtime provider.                                                       |
| `spark.jsl.settings.onnx.cacheFolder`                    | `<cache_folder>/.onnx_cache` | Local folder where unzipped ONNX models are kept, so a model is unzipped on its first load only. Takes about as much disk space as the models themselves. Leave empty to turn it off.                                                                                                             |
| `spark.jsl.settings.serialization.fallbackLogMode`      | `off`                | Controls model fallback-loader diagnostics. Valid values are `off`, `summary`, and `full` (case-insensitive). This setting changes observability only; it does not enable or disable fallback loading.                                                                              |

### Fallback loader logging

When primary model deserialization fails but a compatibility fallback is available, use
`spark.jsl.settings.serialization.fallbackLogMode` to control the model-level diagnostic:

- `off` (default): do not emit a fallback-loader message;
- `summary`: emit one single-line warning with the model type and root cause; dynamic exception
  text is limited to 200 characters;
- `full`: emit the same summary and the complete original exception stack trace.

Unsupported values are treated as `off` and produce a concise configuration warning. The mode
controls logging only: fallback execution and error propagation remain unchanged. It suppresses
only the Spark NLP model-level fallback message, so Spark may still emit executor errors before
the fallback reader begins.

**Scala:**

```scala
spark.conf.set(
  "spark.jsl.settings.serialization.fallbackLogMode",
  "summary")
```

**Python:**

```python
spark.conf.set(
    "spark.jsl.settings.serialization.fallbackLogMode",
    "summary",
)
```

**spark-submit:**

```bash
spark-submit \
  --conf spark.jsl.settings.serialization.fallbackLogMode=full \
  your_application.py
```

</div><div class="h3-box" markdown="1">

### ONNX CUDA native-dependency recovery

Spark NLP first registers the ONNX Runtime CUDA provider normally. If registration succeeds, it does not inspect preload configuration, search the filesystem, call `System.load`, or retry. If registration fails because a required CUDA shared library cannot be loaded, Spark NLP can preload already-installed libraries inside the executor JVM and retry provider registration once with fresh provider and session-option objects.

- `search` (default): resolve the packaged provider's dependency manifest from trusted operator directories, runtime and linker paths, and a bounded search under generic installation roots. Resolution fails on missing or ambiguous candidates, and every group- or world-writable library is rejected.
- `explicit`: validate the configured complete ordered list of absolute regular files and load those exact canonical files without searching. A group-writable library is accepted only when its owner and group exactly match the authenticated executor identity; use this exception only on a platform with a documented guarantee that the executor group is exclusive to the authenticated executor identity.
- `off`: preserve the legacy failure path without reading the paths setting, discovery, preload, or retry.

All enabled modes fail closed. Recovery never silently falls back to CPU, does not install or bundle CUDA, does not use Python discovery, and is independent from model warm-up. Native-library paths are runtime Spark configuration and are not persisted in models.

Before any native load, Spark NLP canonicalizes and validates the complete manifest. Each library must be a readable ELF64 shared object whose architecture and uniquely mapped `DT_SONAME` match the current runtime and required manifest entry. The library and every canonical ancestor must be owned by `root` or the authenticated POSIX executor identity. Library files must not be world-writable. Search mode rejects group-writable libraries; explicit mode permits group-write only for a file whose owner and group exactly match the authenticated executor identity. Every canonical ancestor remains non-group-writable and non-world-writable. Filesystems without POSIX ownership and permission attributes are rejected. Search symlinks must remain inside their approved canonical root, and directory symlinks are not traversed.

Filesystem work is capped across discovery tiers at 20,000 visited entries, including path-list entries and configured directory canonicalization attempts. The configured preload path-list value and the aggregate runtime-derived path-list text each have an independent 1 MiB cap before trimming or splitting. Generic installation-root and linker-configuration traversal has a maximum depth of 6. The aggregate linker-configuration input across the root file and all recursive includes is capped at 1 MiB. Fixed-path `ldconfig -p` output is separately capped at 1 MiB, and `ldconfig` must terminate within 2 seconds after normal completion or forced destruction. Exceeding any limit fails recovery instead of broadening the search.

Example explicit configuration on Linux:

```bash
--conf spark.jsl.settings.onnx.cuda.preload.mode=explicit \
--conf spark.jsl.settings.onnx.cuda.preload.paths=/absolute/cuda/libcudart.so.12:/absolute/cuda/libcublasLt.so.12:/absolute/cuda/libcublas.so.12:/absolute/cuda/libcurand.so.10:/absolute/cuda/libcufft.so.11:/absolute/cuda/libcudnn.so.9
```

The exact SONAME inventory is version-coupled to the ONNX Runtime GPU provider packaged by Spark NLP. Reconcile it against `libonnxruntime_providers_cuda.so` whenever the ONNX Runtime dependency changes.

### How to set Spark NLP Configuration

**SparkSession:**

You can use `.config()` during SparkSession creation to set Spark NLP configurations.

```python
from pyspark.sql import SparkSession

spark = SparkSession.builder
    .master("local[*]")
    .config("spark.driver.memory", "16G")
    .config("spark.driver.maxResultSize", "0")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.kryoserializer.buffer.max", "2000m")
    .config("spark.jsl.settings.pretrained.cache_folder", "sample_data/pretrained")
    .config("spark.jsl.settings.storage.cluster_tmp_dir", "sample_data/storage")
    .config("spark.jars.packages", "com.johnsnowlabs.nlp:spark-nlp_2.12:{{ site.sparknlp_version }}")
    # Apache Spark 4.0.0 (Scala 2.13): com.johnsnowlabs.nlp:spark-nlp-spark400_2.13:{{ site.sparknlp_version }}
    # Apache Spark 4.0.1, 4.1.0, 4.1.1, 4.1.2 (Scala 2.13): com.johnsnowlabs.nlp:spark-nlp_2.13:{{ site.sparknlp_version }}
    .getOrCreate()
```

**spark-shell:**

```sh
spark-shell \
  --driver-memory 16g \
  --conf spark.driver.maxResultSize=0 \
  --conf spark.serializer=org.apache.spark.serializer.KryoSerializer
  --conf spark.kryoserializer.buffer.max=2000M \
  --conf spark.jsl.settings.pretrained.cache_folder="sample_data/pretrained" \
  --conf spark.jsl.settings.storage.cluster_tmp_dir="sample_data/storage" \
  --packages com.johnsnowlabs.nlp:spark-nlp_2.12:{{ site.sparknlp_version }}
```

On Apache Spark 4.0.0, use `com.johnsnowlabs.nlp:spark-nlp-spark400_2.13:{{ site.sparknlp_version }}`; on Apache Spark 4.0.1,
4.1.0, 4.1.1, or 4.1.2, use `com.johnsnowlabs.nlp:spark-nlp_2.13:{{ site.sparknlp_version }}`.

**pyspark:**

```sh
pyspark \
  --driver-memory 16g \
  --conf spark.driver.maxResultSize=0 \
  --conf spark.serializer=org.apache.spark.serializer.KryoSerializer
  --conf spark.kryoserializer.buffer.max=2000M \
  --conf spark.jsl.settings.pretrained.cache_folder="sample_data/pretrained" \
  --conf spark.jsl.settings.storage.cluster_tmp_dir="sample_data/storage" \
  --packages com.johnsnowlabs.nlp:spark-nlp_2.12:{{ site.sparknlp_version }}
```

On Apache Spark 4.0.0, use `com.johnsnowlabs.nlp:spark-nlp-spark400_2.13:{{ site.sparknlp_version }}`; on Apache Spark 4.0.1,
4.1.0, 4.1.1, or 4.1.2, use `com.johnsnowlabs.nlp:spark-nlp_2.13:{{ site.sparknlp_version }}`.

**Databricks:**

On a new cluster or existing one you need to add the following to the `Advanced Options -> Spark` tab:

```bash
spark.kryoserializer.buffer.max 2000M
spark.serializer org.apache.spark.serializer.KryoSerializer
spark.jsl.settings.pretrained.cache_folder dbfs:/PATH_TO_CACHE
spark.jsl.settings.storage.cluster_tmp_dir dbfs:/PATH_TO_STORAGE
spark.jsl.settings.annotator.log_folder dbfs:/PATH_TO_LOGS
```

NOTE: If this is an existing cluster, after adding new configs or changing existing properties you need to restart it.

#### Additional Configuration for Databricks
When running Email Reader feature `sparknlp.read().email("./email-files")` on Databricks, it is necessary to include the following Spark configurations to avoid dependency conflicts:

```bash
spark.driver.userClassPathFirst true
spark.executor.userClassPathFirst true
```
These configurations are required because the Databricks runtime environment includes a bundled version of the `com.sun.mail:jakarta.mail` library, which conflicts with `jakarta.activation`.
By setting these properties, the application ensures that the user-provided libraries take precedence over those bundled in the Databricks environment, resolving the dependency conflict.

#### Databricks Unity Catalog Volumes and pretrained models

Databricks documents that some JVM-based operations do not support reading from or writing to Unity Catalog Volumes through standard `/Volumes/...` paths. See the official Databricks guidance here:

[Databricks documentation: Work with files on Databricks](https://docs.databricks.com/aws/en/files/)

Spark NLP pretrained downloads rely on JVM-side file operations for download, move, and unzip. Because of this Databricks limitation, Unity Catalog Volumes are not supported as Spark NLP download/cache targets for `spark.jsl.settings.pretrained.cache_folder`, `spark.jsl.settings.storage.cluster_tmp_dir`, or `spark.jsl.settings.annotator.log_folder`.

For Databricks environments that store pretrained models on a Unity Catalog Volume, the supported workaround is to place the model artifacts on the Volume outside the Spark NLP `.pretrained()` flow and then load them directly with `.load(model_path)`.

**Load a model already stored on a Unity Catalog Volume**

```python
from sparknlp.annotator import NerDLModel

model_path = "/Volumes/<catalog>/<schema>/<volume>/cache_pretrained/ner_dl_en_2.4.3_2.4_1584624950746"

ner_model = NerDLModel.load(model_path) \
    .setInputCols(["sentence", "token", "embeddings"]) \
    .setOutputCol("ner")
```

</div><div class="h3-box" markdown="1">

### S3 Integration

**Logging:**

To configure S3 path for logging while training models. We need to set up AWS credentials as well as an S3 path

```bash
spark.conf.set("spark.jsl.settings.annotator.log_folder", "s3://my/s3/path/logs")
spark.conf.set("spark.jsl.settings.aws.credentials.access_key_id", "MY_KEY_ID")
spark.conf.set("spark.jsl.settings.aws.credentials.secret_access_key", "MY_SECRET_ACCESS_KEY")
spark.conf.set("spark.jsl.settings.aws.s3_bucket", "my.bucket")
spark.conf.set("spark.jsl.settings.aws.region", "my-region")
```

Now you can check the log on your S3 path defined in *spark.jsl.settings.annotator.log_folder* property.
Make sure to use the prefix *s3://*, otherwise it will use the default configuration.

**Tensorflow Graphs:**

To reference S3 location for downloading graphs. We need to set up AWS credentials

```bash
spark.conf.set("spark.jsl.settings.aws.credentials.access_key_id", "MY_KEY_ID")
spark.conf.set("spark.jsl.settings.aws.credentials.secret_access_key", "MY_SECRET_ACCESS_KEY")
spark.conf.set("spark.jsl.settings.aws.region", "my-region")
```

**MFA Configuration:**

In case your AWS account is configured with MFA. You will need first to get temporal credentials and add session token
to the configuration as shown in the examples below
For logging:

```bash
spark.conf.set("spark.jsl.settings.aws.credentials.session_token", "MY_TOKEN")
```

An example of a bash script that gets temporal AWS credentials can be
found [here](https://github.com/JohnSnowLabs/spark-nlp/blob/master/scripts/aws_tmp_credentials.sh)
This script requires three arguments:

```bash
./aws_tmp_credentials.sh iam_user duration serial_number
```

**Temporary storage:**

Annotators that use a storage index, such as `WordEmbeddingsModel`, may copy it to `spark.jsl.settings.storage.cluster_tmp_dir` so executors can read it. On clusters where executors do not share a disk, such as AWS EMR Serverless, point it at S3:

```bash
spark.jsl.settings.storage.cluster_tmp_dir s3://my-bucket/sparknlp-tmp
```

Spark NLP writes into a `<random id>_cdx` subfolder and deletes it when the Spark application ends. Other jobs' subfolders and the base path are left alone, so jobs can share one base path. Call `spark.stop()` at the end of the job: without it, the cleanup runs during driver shutdown and may not finish.

The IAM role needs `s3:ListBucket` on the bucket, and `s3:PutObject`, `s3:GetObject` and `s3:DeleteObject` on the prefix:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::my-bucket"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
      "Resource": "arn:aws:s3:::my-bucket/sparknlp-tmp/*"
    }
  ]
}
```

For buckets encrypted with SSE-KMS, also allow `kms:GenerateDataKey` and `kms:Decrypt` on the key. Without `s3:DeleteObject` the job still finishes, and the driver log names the folder that was left behind. A driver that crashes cannot clean up, so an S3 lifecycle rule on the prefix is a useful backstop.

### GCS temporary storage

For a Spark cluster whose executors do not share the driver's disk, configure a bucket and prefix **before** starting Spark:

```text
spark.jsl.settings.storage.cluster_tmp_dir=gs://my-bucket/sparknlp-tmp
```

The Hadoop Cloud Storage connector must support `gs://` on the driver **and** executors; the `google-cloud-storage` Java SDK included by Spark NLP is not a replacement for that connector. Dataproc includes the Hadoop connector on its cluster nodes. On other Spark distributions, install a connector version compatible with their Hadoop runtime and configure its `fs.gs.impl` according to the connector's instructions. Use the cluster's workload identity or service account; do not put a JSON key in source code. The identity needs object create, get and list access for staging and distributing the index, plus delete for cleanup (`storage.objects.create`, `storage.objects.get`, `storage.objects.list`, `storage.objects.delete`) scoped to the bucket/prefix where practical. Spark NLP copies the index to a per-application `<random id>_cdx` folder; executors fetch and open local copies rather than querying GCS for every token. Cleanup runs when the Spark application ends, not when a pipeline finishes. Call `spark.stop()` when the job is done. If cleanup lacks permission or the driver exits abruptly, the folder may remain; set an appropriate bucket lifecycle policy as a backstop.

Before running this example, upload a UTF-8 `words.txt` dictionary to `gs://my-bucket/sparknlp-fixtures/words.txt` containing these two lines:

```text
hello 0.1 0.2 0.3 0.4
world 0.4 0.3 0.2 0.1
```

The driver must be able to read that GCS source file; a driver-local temporary file may instead be resolved against the cluster's default HDFS filesystem. Run the example with the matching Spark NLP JAR and Python package on a supported Dataproc Spark 3 or Spark 4 cluster (or another cluster with the Hadoop GCS connector):

```python
from pyspark.ml import Pipeline
from pyspark.sql import SparkSession
from sparknlp.base import DocumentAssembler
from sparknlp.annotator import Tokenizer, WordEmbeddings
from sparknlp.common import ReadAs

spark = (SparkSession.builder
         .appName("gcs-word-embeddings")
         .config("spark.jsl.settings.storage.cluster_tmp_dir", "gs://my-bucket/sparknlp-tmp")
         .getOrCreate())

stages = [
    DocumentAssembler().setInputCol("text").setOutputCol("document"),
    Tokenizer().setInputCols("document").setOutputCol("token"),
    WordEmbeddings().setStoragePath("gs://my-bucket/sparknlp-fixtures/words.txt", ReadAs.TEXT)
        .setStorageRef("gcs_demo").setDimension(4)
        .setInputCols("document", "token").setOutputCol("embeddings"),
]
data = spark.createDataFrame([("hello world",), ("hello",)], ["text"]).repartition(2)
result = Pipeline(stages=stages).fit(data).transform(data)
result.selectExpr("explode(embeddings) as embedding").select("embedding.result").show()

spark.stop()
```

</div>
