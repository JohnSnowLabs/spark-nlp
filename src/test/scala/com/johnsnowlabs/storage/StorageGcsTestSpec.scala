/*
 * Copyright 2017-2026 John Snow Labs
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.johnsnowlabs.storage

import com.johnsnowlabs.tags.{FastTest, SlowTest}
import com.johnsnowlabs.nlp.DocumentAssembler
import com.johnsnowlabs.nlp.annotator.Tokenizer
import com.johnsnowlabs.nlp.embeddings.WordEmbeddings
import com.johnsnowlabs.nlp.util.io.ReadAs
import com.johnsnowlabs.util.{ConfigHelper, ConfigLoader}
import org.apache.commons.io.FileUtils
import org.apache.hadoop.fs.{Path, RawLocalFileSystem}
import org.apache.spark.SparkFiles
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.sql.SparkSession
import org.scalatest.BeforeAndAfterEach
import org.scalatest.flatspec.AnyFlatSpec

import java.io.{File, IOException}
import java.net.URI
import java.nio.file.{AccessDeniedException, Files}

/** An in-process Hadoop gs filesystem; no cloud credentials or bucket are needed. */
class FakeGcsFileSystem extends RawLocalFileSystem {
  override def getUri: URI = URI.create("gs://test-bucket/")
  override def getScheme: String = "gs"
  override def pathToFile(path: Path): File = new File(path.toUri.getPath)
}

class DenyingGcsFileSystem extends FakeGcsFileSystem {
  override def copyFromLocalFile(
      delSrc: Boolean,
      overwrite: Boolean,
      src: Path,
      dst: Path): Unit =
    throw new AccessDeniedException(dst.toString)

  override def delete(path: Path, recursive: Boolean): Boolean =
    throw new AccessDeniedException(path.toString)
}

class StorageGcsTestSpec extends AnyFlatSpec with BeforeAndAfterEach {
  private var root: File = _
  private var previousGcsImpl: Option[String] = None
  private var previousCacheSetting: Option[String] = None
  // Spark snapshots its Hadoop configuration for executor file fetching at startup.
  private val spark = SparkSession
    .builder()
    .master("local[2]")
    .appName("storage-gcs-test")
    .config("spark.hadoop.fs.gs.impl", classOf[FakeGcsFileSystem].getName)
    .config("spark.hadoop.fs.gs.impl.disable.cache", "true")
    .getOrCreate()

  override def beforeEach(): Unit = {
    root = Files.createTempDirectory("sparknlp_gcs_storage_").toFile
    val conf = spark.sparkContext.hadoopConfiguration
    previousGcsImpl = Option(conf.get("fs.gs.impl"))
    previousCacheSetting = Option(conf.get("fs.gs.impl.disable.cache"))
    conf.set("fs.gs.impl", classOf[FakeGcsFileSystem].getName)
    conf.setBoolean("fs.gs.impl.disable.cache", true)
  }

  override def afterEach(): Unit = {
    val conf = spark.sparkContext.hadoopConfiguration
    StorageTmpDirCleanup.cleanup(conf)
    previousGcsImpl match {
      case Some(value) => conf.set("fs.gs.impl", value)
      case None => conf.unset("fs.gs.impl")
    }
    previousCacheSetting match {
      case Some(value) => conf.set("fs.gs.impl.disable.cache", value)
      case None => conf.unset("fs.gs.impl.disable.cache")
    }
    FileUtils.deleteDirectory(root)
  }

  private def locator(location: String): StorageLocator =
    new StorageLocator("EMBEDDINGS", "gcsfixture", spark) {
      override protected def getTmpLocation: String = location
    }

  "StorageLocator" should "keep the GCS bucket and prefix for the index and register only its temporary folder" taggedAs FastTest in {
    val location = s"gs://test-bucket${root.getAbsolutePath}/job_cdx"
    val index = locator(location)

    assert(index.clusterFilePath == new Path(location, "EMBEDDINGS_gcsfixture"))
    assert(index.destinationScheme == "gs")
    assert(StorageTmpDirCleanup.pending.contains(new Path(location)))
  }

  it should "reject a gs URI without a bucket" taggedAs FastTest in {
    val error = intercept[IllegalArgumentException] {
      locator("gs:///missing-bucket/job_cdx")
    }
    assert(error.getMessage.contains("bucket"))
  }

  it should "identify a missing Hadoop GCS connector" taggedAs FastTest in {
    spark.sparkContext.hadoopConfiguration.unset("fs.gs.impl")
    val error = intercept[IllegalArgumentException] {
      locator("gs://test-bucket/test_cdx")
    }
    assert(error.getMessage.contains("GCS connector"))
  }

  it should "identify a configured GCS connector class that is not on the classpath" taggedAs FastTest in {
    spark.sparkContext.hadoopConfiguration.set("fs.gs.impl", "missing.GcsFileSystem")
    val error = intercept[IllegalArgumentException] {
      locator("gs://test-bucket/test_cdx")
    }
    assert(error.getMessage.contains("GCS connector"))
    assert(error.getCause != null)
  }

  it should "report destination permission failures without losing the original cause" taggedAs FastTest in {
    val source = Files.createDirectory(root.toPath.resolve("index"))
    Files.write(source.resolve("CURRENT"), "index fixture".getBytes("UTF-8"))
    val conf = spark.sparkContext.hadoopConfiguration
    conf.set("fs.gs.impl", classOf[DenyingGcsFileSystem].getName)
    val index = locator(s"gs://test-bucket${root.getAbsolutePath}/denied_cdx")

    val error = intercept[IOException] {
      StorageHelper.sendToCluster(
        new Path(source.toUri),
        index.clusterFilePath,
        index.clusterFileName,
        index.destinationScheme,
        spark.sparkContext)
    }
    assert(error.getMessage.contains("storage.objects.create"))
    assert(error.getCause.isInstanceOf[AccessDeniedException])
    assert(StorageTmpDirCleanup.isPermissionDenied(error.getCause))
    assert(StorageTmpDirCleanup.isPermissionDenied(new IOException("403 Forbidden")))
    assert(!StorageTmpDirCleanup.isPermissionDenied(new IOException("Connection reset")))
    assert(StorageTmpDirCleanup.cleanup(conf) == Seq(index.clusterFilePath.getParent))
    assert(StorageTmpDirCleanup.pending.isEmpty)
  }

  it should "delete only the registered gs temporary folder and preserve the base prefix" taggedAs FastTest in {
    val base = Files.createDirectory(root.toPath.resolve("base"))
    Files.write(base.resolve("keep.txt"), "keep".getBytes("UTF-8"))
    val index = locator(s"gs://test-bucket${base.toAbsolutePath}/job_cdx")
    Files.createDirectories(root.toPath.resolve("base/job_cdx"))
    Files.write(root.toPath.resolve("base/job_cdx/CURRENT"), "data".getBytes("UTF-8"))

    assert(StorageTmpDirCleanup.cleanup(spark.sparkContext.hadoopConfiguration).isEmpty)
    assert(!Files.exists(root.toPath.resolve("base/job_cdx")))
    assert(Files.exists(base.resolve("keep.txt")))
    assert(index.destinationScheme == "gs")
  }

  // Spark's executor Hadoop configuration is immutable after SparkContext starts. These
  // distribution tests require a fresh Spark application: sbt 'Slow / testOnly *StorageGcsTestSpec'.
  "StorageHelper" should "copy a local index through the gs filesystem and distribute it to Spark workers" taggedAs SlowTest in {
    assume(
      spark.sparkContext.getConf
        .getOption("spark.hadoop.fs.gs.impl")
        .contains(classOf[FakeGcsFileSystem].getName),
      "Run this suite on a fresh SparkContext with the fake gs connector configured at startup")
    val source = Files.createDirectory(root.toPath.resolve("index"))
    Files.write(source.resolve("CURRENT"), "index fixture".getBytes("UTF-8"))
    val location = s"gs://test-bucket${root.getAbsolutePath}/job_cdx"
    val index = locator(location)
    StorageHelper.sendToCluster(
      new Path(source.toUri),
      index.clusterFilePath,
      index.clusterFileName,
      index.destinationScheme,
      spark.sparkContext)

    assert(Files.exists(root.toPath.resolve("job_cdx/EMBEDDINGS_gcsfixture/CURRENT")))
    val existsOnWorkers = spark.sparkContext
      .parallelize(Seq(1, 2), 2)
      .mapPartitions { _ =>
        Iterator(new File(SparkFiles.get("EMBEDDINGS_gcsfixture"), "CURRENT").exists())
      }
      .collect()
    assert(existsOnWorkers.toSeq == Seq(true, true))
  }

  "WordEmbeddings" should "fit and infer with a gs-backed temporary index" taggedAs SlowTest in {
    assume(
      spark.sparkContext.getConf
        .getOption("spark.hadoop.fs.gs.impl")
        .contains(classOf[FakeGcsFileSystem].getName),
      "Run this suite on a fresh SparkContext with the fake gs connector configured at startup")
    val base = s"gs://test-bucket${root.getAbsolutePath}/embeddings"
    spark.conf.set(ConfigHelper.storageTmpDir, base)
    assume(
      ConfigLoader.getConfigStringValue(ConfigHelper.storageTmpDir).startsWith(base),
      "cluster_tmp_dir was already captured by another suite; run this suite alone")

    val data = spark.read
      .option("header", "true")
      .csv("src/test/resources/embeddings/clinical_words.txt")
      .filter("word IN ('diagnosis', 'diabetes')")
      .withColumnRenamed("word", "text")
      .repartition(2)
    val document = new DocumentAssembler().setInputCol("text").setOutputCol("document")
    val tokenizer = new Tokenizer().setInputCols("document").setOutputCol("token")
    val embeddings = new WordEmbeddings()
      .setStoragePath("src/test/resources/random_embeddings_dim4.txt", ReadAs.TEXT)
      .setDimension(4)
      .setStorageRef("gcs_test")
      .setInputCols("document", "token")
      .setOutputCol("embeddings")
    val model = new Pipeline().setStages(Array(document, tokenizer, embeddings)).fit(data)
    val results = model
      .transform(data)
      .select("text", "embeddings")
      .collect()

    assert(results.length == 2)
    assert(results.map(_.getString(0)).toSet == Set("diagnosis", "diabetes"))
    assert(results.forall { row =>
      val annotation = row.getSeq[org.apache.spark.sql.Row](1).head
      annotation.getString(3) == row.getString(0) &&
      annotation.getMap[String, String](4)("isOOV") == "false" &&
      annotation.getSeq[Float](5).exists(_ != 0f)
    })
    assert(Files.exists(root.toPath.resolve("embeddings")))

    val savedPath = root.toPath.resolve("saved-pipeline")
    model.write.save(savedPath.toString)
    val reloaded = PipelineModel.load(savedPath.toString)
    val reloadedResults = reloaded.transform(data).select("text", "embeddings").collect()
    assert(reloadedResults.map(_.getString(0)).toSet == results.map(_.getString(0)).toSet)
    assert(reloadedResults.forall { row =>
      val annotation = row.getSeq[org.apache.spark.sql.Row](1).head
      annotation.getMap[String, String](4)("isOOV") == "false" &&
      annotation.getSeq[Float](5).exists(_ != 0f)
    })
  }
}
