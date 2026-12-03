/*
 * Copyright 2017-2025 John Snow Labs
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
package com.johnsnowlabs.partition.util

import org.apache.commons.io.IOUtils
import org.apache.hadoop.fs.Path
import org.apache.hadoop.io.compress.CompressionCodecFactory
import org.apache.spark.input.PortableDataStream
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.jsoup.Jsoup

import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.charset.{Charset, StandardCharsets}
import java.nio.file.Files
import scala.util.Try

object PartitionHelper {

  def datasetWithBinaryFile(sparkSession: SparkSession, contentPath: String): DataFrame = {
    import sparkSession.implicits._
    val binaryFilesRDD = sparkSession.sparkContext.binaryFiles(contentPath)
    val byteArrayRDD = binaryFilesRDD.map { case (path, portableDataStream) =>
      val byteArray = portableDataStream.toArray()
      (path, byteArray)
    }
    byteArrayRDD.toDF("path", "content")
  }

  def datasetWithTextFile(sparkSession: SparkSession, contentPath: String): DataFrame = {
    import sparkSession.implicits._
    sparkSession.sparkContext
      .binaryFiles(contentPath)
      .map { case (path, stream) => (path, decodeText(readBytes(path, stream))) }
      .toDF("path", "content")
  }

  /** Reads a file's bytes the way wholeTextFiles does: a compressed file (.gz, .bz2, ... by
    * extension) is decompressed with its Hadoop codec first.
    */
  private def readBytes(path: String, stream: PortableDataStream): Array[Byte] = {
    val codec = new CompressionCodecFactory(stream.getConfiguration).getCodec(new Path(path))
    if (codec == null) stream.toArray()
    else {
      val in = codec.createInputStream(stream.open())
      try IOUtils.toByteArray(in)
      finally in.close()
    }
  }

  /** Decodes file bytes, keeping valid UTF-8 exactly as wholeTextFiles did.
    *   - A UTF-16 BOM (Word's "Save as Web Page" with Unicode) decodes as UTF-16.
    *   - Valid UTF-8 decodes as UTF-8, whatever a `<meta>` tag claims.
    *   - Otherwise the charset declared by an HTML `<meta>` or XML declaration in the first 64 KB
    *     is used, e.g. the windows-1252 Word and Outlook often save. A declared UTF-16/32 is
    *     ignored, as browsers do, since these bytes have no BOM.
    *   - With no usable declaration, invalid bytes become U+FFFD as before.
    */
  def decodeText(bytes: Array[Byte]): String = {
    val utf16Bom = bytes.length >= 2 &&
      ((bytes(0) == 0xff.toByte && bytes(1) == 0xfe.toByte) ||
        (bytes(0) == 0xfe.toByte && bytes(1) == 0xff.toByte))
    if (utf16Bom) new String(bytes, StandardCharsets.UTF_16)
    else
      Try(StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes)).toString)
        .getOrElse {
          val head = new ByteArrayInputStream(bytes, 0, math.min(bytes.length, 64 * 1024))
          val declared = Jsoup.parse(head, null, "").charset()
          val charset = if (declared.name.startsWith("UTF-")) StandardCharsets.UTF_8 else declared
          new String(bytes, charset)
        }
  }

  def isStringContent(contentType: String): Boolean = {
    contentType match {
      case "text/plain" | "text/html" | "text/markdown" | "application/xml" | "text/csv" |
          "text/rtf" | "application/rtf" | "text/tsv" | "url" =>
        true
      case _ => false
    }
  }

  def datasetWithTextFileEncoding(
      sparkSession: SparkSession,
      contentPath: String,
      encoding: String): DataFrame = {
    import sparkSession.implicits._
    val fs = new java.io.File(contentPath)
    val files =
      if (fs.isDirectory) fs.listFiles.filter(_.isFile).map(_.getPath)
      else Array(contentPath)
    val fileContents = files.map { path =>
      val content =
        new String(Files.readAllBytes(java.nio.file.Paths.get(path)), Charset.forName(encoding))
      (path, content)
    }
    sparkSession.sparkContext.parallelize(fileContents).toDF("path", "content")
  }

}
