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

import com.johnsnowlabs.tags.SlowTest
import org.apache.commons.io.FileUtils
import org.apache.hadoop.fs.{Path, RawLocalFileSystem}
import org.apache.spark.SparkFiles
import org.apache.spark.sql.SparkSession
import org.scalatest.BeforeAndAfterEach
import org.scalatest.flatspec.AnyFlatSpec

import java.io.File
import java.net.URI
import java.nio.file.{Files, Paths}

class FakeStorageHdfsFileSystem extends RawLocalFileSystem {
  override def getUri: URI = URI.create("hdfs://test-namenode/")
  override def getScheme: String = "hdfs"
}

/** Run alone so Spark workers receive the fake S3A connector before SparkContext starts. */
class StorageS3RoutingTestSpec extends AnyFlatSpec with BeforeAndAfterEach {
  private val spark = SparkSession
    .builder()
    .master("local[2]")
    .appName("storage-s3-routing-test")
    .config("spark.hadoop.fs.s3a.impl", classOf[FakeS3FileSystem].getName)
    .config("spark.hadoop.fs.s3a.impl.disable.cache", "true")
    .getOrCreate()

  private var root: File = _
  private var previousDefault: Option[String] = None
  private var previousHdfsImpl: Option[String] = None

  override def beforeEach(): Unit = {
    val tmp = Paths.get(sys.env.getOrElse("TMPDIR", System.getProperty("java.io.tmpdir")))
    root = Files.createTempDirectory(tmp, "sparknlp_s3_routing_").toFile
    val conf = spark.sparkContext.hadoopConfiguration
    previousDefault = Option(conf.get("fs.defaultFS"))
    previousHdfsImpl = Option(conf.get("fs.hdfs.impl"))
    conf.set("fs.s3a.impl", classOf[FakeS3FileSystem].getName)
    conf.setBoolean("fs.s3a.impl.disable.cache", true)
  }

  override def afterEach(): Unit = {
    val conf = spark.sparkContext.hadoopConfiguration
    StorageTmpDirCleanup.cleanup(conf)
    previousDefault match {
      case Some(value) => conf.set("fs.defaultFS", value)
      case None => conf.unset("fs.defaultFS")
    }
    previousHdfsImpl match {
      case Some(value) => conf.set("fs.hdfs.impl", value)
      case None => conf.unset("fs.hdfs.impl")
    }
    FileUtils.deleteDirectory(root)
  }

  private def stage(defaultFs: String, ref: String): Unit = {
    assume(
      spark.sparkContext.getConf
        .getOption("spark.hadoop.fs.s3a.impl")
        .contains(classOf[FakeS3FileSystem].getName),
      "Run this suite alone with the fake S3A connector configured before Spark starts")
    val conf = spark.sparkContext.hadoopConfiguration
    conf.set("fs.defaultFS", defaultFs)
    if (defaultFs.startsWith("hdfs:")) {
      conf.set("fs.hdfs.impl", classOf[FakeStorageHdfsFileSystem].getName)
      conf.setBoolean("fs.hdfs.impl.disable.cache", true)
    }
    val source = Files.createDirectory(root.toPath.resolve("source"))
    Files.write(source.resolve("CURRENT"), "index fixture".getBytes("UTF-8"))
    val base = root.toPath.resolve("configured")
    Files.createDirectories(base)
    Files.write(base.resolve("keep.txt"), "keep".getBytes("UTF-8"))
    val location = s"s3a://test-bucket${base.toAbsolutePath}/job_cdx"
    val locator = new StorageLocator("EMBEDDINGS", ref, spark) {
      override protected def getTmpLocation: String = location
    }
    val dst = locator.clusterFilePath
    assert(locator.destinationScheme == "s3a")
    StorageHelper.sendToCluster(
      new Path(source.toUri),
      dst,
      locator.clusterFileName,
      locator.destinationScheme,
      spark.sparkContext)

    assert(Files.exists(base.resolve(s"job_cdx/${locator.clusterFileName}/CURRENT")))
    val fileName = locator.clusterFileName
    val onWorkers = spark.sparkContext
      .parallelize(Seq(1, 2), 2)
      .mapPartitions { _ =>
        Iterator(new File(SparkFiles.get(fileName), "CURRENT").exists())
      }
      .collect()
    assert(onWorkers.toSeq == Seq(true, true))
    assert(StorageTmpDirCleanup.cleanup(conf).isEmpty)
    assert(!Files.exists(base.resolve("job_cdx")))
    assert(Files.exists(base.resolve("keep.txt")))
  }

  "Explicit S3A storage" should "stage the index for workers when the default filesystem is local" taggedAs SlowTest in {
    stage("file:///", "s3_file_default")
  }

  it should "stage the index for workers when the default filesystem is HDFS" taggedAs SlowTest in {
    stage("hdfs://test-namenode/", "s3_hdfs_default")
  }
}
