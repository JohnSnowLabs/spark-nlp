/*
 * Copyright 2017-2022 John Snow Labs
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
package com.johnsnowlabs.client.gcp

import com.google.api.client.http.HttpTransport
import com.google.api.client.http.javanet.NetHttpTransport
import com.google.auth.http.HttpTransportFactory
import com.google.cloud.http.HttpTransportOptions
import com.google.cloud.storage.{BlobId, BlobInfo, Storage, StorageOptions}
import com.johnsnowlabs.client.CloudStorage
import com.johnsnowlabs.nlp.util.io.ResourceHelper
import com.johnsnowlabs.util.{ConfigHelper, ConfigLoader}
import org.apache.hadoop.fs.{FileSystem, Path}
import org.sparkproject.guava.collect.Iterables

import java.io.{File, InputStream}
import javax.net.ssl.SSLSocket
import scala.collection.JavaConverters._

class GCPGateway(projectId: String = ConfigLoader.getConfigStringValue(ConfigHelper.gcpProjectId))
    extends CloudStorage {

  private lazy val storageClient: Storage = {
    if (projectId == null || projectId.isEmpty) {
      throw new UnsupportedOperationException(
        "projectId argument is mandatory to create GCP Storage client.")
    }

    GCPGateway.buildStorageOptionsBuilder(projectId).build().getService
  }

  override def doesBucketPathExist(bucketName: String, filePath: String): Boolean = {
    val storage = GCPGateway.buildStorageOptionsBuilder(projectId).build().getService
    val blobs = storage.list(
      bucketName,
      Storage.BlobListOption.prefix(filePath),
      Storage.BlobListOption.currentDirectory)

    val blobsSize = Iterables.size(blobs.iterateAll())
    blobsSize > 0
  }

  override def copyFileToBucket(
      bucketName: String,
      destinationPath: String,
      inputStream: InputStream): Unit = {
    val blobId = BlobId.of(bucketName, destinationPath)
    val blobInfo = BlobInfo.newBuilder(blobId).build
    storageClient.createFrom(blobInfo, inputStream)
  }

  override def copyInputStreamToBucket(
      bucketName: String,
      filePath: String,
      sourceFilePath: String): Unit = {
    val fileSystem = FileSystem.get(ResourceHelper.spark.sparkContext.hadoopConfiguration)
    val inputStream = fileSystem.open(new Path(sourceFilePath))
    val blobInfo = BlobInfo.newBuilder(bucketName, filePath).build()
    storageClient.createFrom(blobInfo, inputStream)
  }

  override def downloadFilesFromBucketToDirectory(
      bucketName: String,
      filePath: String,
      directoryPath: String,
      isIndex: Boolean = false): Unit = {
    try {
      val blobs = storageClient
        .list(bucketName, Storage.BlobListOption.prefix(filePath))
        .getValues
        .asScala
        .toArray

      blobs.foreach { blob =>
        val blobName = blob.getName
        val file = new File(s"$directoryPath/$blobName")

        if (blobName.endsWith("/")) {
          file.mkdirs()
        } else {
          file.getParentFile.mkdirs()
          blob.downloadTo(file.toPath)
        }
      }
    } catch {
      case e: Exception =>
        throw new Exception(
          "Error when downloading files from GCP Storage directory: " + e.getMessage)
    }
  }

}

private[gcp] object GCPGateway {

  private val conscryptClassName = "org.conscrypt.Conscrypt"
  private val setNamedGroupsMethodName = "setNamedGroups"

  private object JdkTlsHttpTransportFactory extends HttpTransportFactory with Serializable {
    override def create(): HttpTransport = new NetHttpTransport.Builder().build()
  }

  private[gcp] def isIncompatibleConscryptLoaded(
      classLoader: ClassLoader = getClass.getClassLoader): Boolean = {
    try {
      val conscryptClass = Class.forName(conscryptClassName, false, classLoader)
      conscryptClass.getMethod(
        setNamedGroupsMethodName,
        classOf[SSLSocket],
        classOf[Array[String]])
      false
    } catch {
      case _: NoSuchMethodException => true
      case _: ClassNotFoundException => false
      case _: LinkageError => true
    }
  }

  private[gcp] def buildStorageOptionsBuilder(
      projectId: String,
      useJdkTlsFallback: Boolean = isIncompatibleConscryptLoaded()): StorageOptions.Builder = {
    val builder = StorageOptions.newBuilder().setProjectId(projectId)
    if (useJdkTlsFallback) {
      val transportOptions = HttpTransportOptions
        .newBuilder()
        .setHttpTransportFactory(JdkTlsHttpTransportFactory)
        .build()
      builder.setTransportOptions(transportOptions)
    }
    builder
  }
}
