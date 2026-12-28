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

package com.johnsnowlabs.ml.onnx

import com.johnsnowlabs.util.{ConfigHelper, ConfigLoader, ZipArchiveUtil}
import org.apache.commons.io.FileUtils
import org.apache.hadoop.fs.Path
import org.slf4j.{Logger, LoggerFactory}

import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import java.util.zip.ZipFile
import scala.jdk.CollectionConverters._
import scala.util.Try

/** Keeps unzipped ONNX graphs on the local disk, so a model is unzipped on its first load only.
  *
  * An entry is keyed by the path, size and modification time of the zip it came from, and is
  * removed once that zip is gone or has changed.
  */
private[johnsnowlabs] object OnnxModelCache {

  private val logger: Logger = LoggerFactory.getLogger("OnnxModelCache")

  private val SourceFile = ".source"
  private val StaleStagingMillis = TimeUnit.HOURS.toMillis(1)

  private case class Source(path: String, size: Long, modified: Long) {
    def isCurrent: Boolean = this == Source(new File(path))
    def key: String =
      MessageDigest
        .getInstance("SHA-256")
        .digest(toString.getBytes("UTF-8"))
        .take(8)
        .map("%02x".format(_))
        .mkString
  }

  private object Source {
    def apply(zip: File): Source = Source(zip.getAbsolutePath, zip.length(), zip.lastModified())
  }

  /** None when the cache is turned off with an empty folder. */
  lazy val folder: Option[File] =
    Some(ConfigLoader.getConfigStringValue(ConfigHelper.onnxCacheFolder).trim)
      .filter(_.nonEmpty)
      .map(configured => new File(new Path(configured).toUri.getPath))

  private lazy val sweptFolder: Option[File] = {
    folder.foreach { root =>
      root.mkdirs()
      sweep(root)
    }
    folder
  }

  /** The unzipped graph of `zip`, or None if it can't be cached. */
  def get(zip: File): Option[File] =
    sweptFolder.flatMap { root =>
      val source = Source(zip)
      val dir = new File(root, source.key)
      graphIn(dir).orElse {
        unzip(zip, source, root, dir)
        graphIn(dir)
      }
    }

  /** Removes the graphs that came from the model saved in `modelFolder`. */
  def evict(modelFolder: File): Unit =
    folder.toSeq.flatMap(entriesIn).foreach { dir =>
      if (sourceOf(dir).exists(s => new File(s.path).toPath.startsWith(modelFolder.toPath)))
        FileUtils.deleteQuietly(dir)
    }

  private def entriesIn(root: File): Seq[File] =
    Option(root.listFiles()).toSeq.flatten
      .filter(f => f.isDirectory && f.getName.matches("[0-9a-f]{16}"))

  private def sourceOf(dir: File): Option[Source] = Try {
    val lines = Files.readAllLines(new File(dir, SourceFile).toPath).asScala
    Source(lines.head, lines(1).toLong, lines(2).toLong)
  }.toOption

  private def sweep(root: File): Unit = {
    entriesIn(root).filterNot(sourceOf(_).exists(_.isCurrent)).foreach(FileUtils.deleteQuietly)
    // left by runs that died while unzipping
    Option(root.listFiles()).toSeq.flatten
      .filter(f => f.getName.matches("[0-9a-f]{16}\\.tmp\\d+"))
      .filter(f => System.currentTimeMillis() - f.lastModified() > StaleStagingMillis)
      .foreach(FileUtils.deleteQuietly)
  }

  private def graphIn(dir: File): Option[File] =
    if (sourceOf(dir).isEmpty) None
    else Option(dir.listFiles()).toSeq.flatten.find(_.getName.startsWith(dir.getName + "_"))

  /** Unzips into a staging folder and renames it to `dir`, so `dir` always holds a whole graph.
    */
  private def unzip(zip: File, source: Source, root: File, dir: File): Unit = {
    val archive = new ZipFile(zip)
    try
      archive.entries().asScala.filterNot(_.isDirectory).toList match {
        case entry :: Nil if root.canWrite && root.getUsableSpace > 2 * entry.getSize =>
          val staging = new File(root, s"${dir.getName}.tmp${System.nanoTime()}")
          staging.mkdir()
          try {
            // a graph saved from this cache has the key of its previous entry in its name
            val name = new File(entry.getName).getName.replaceFirst("^[0-9a-f]{16}_", "")
            ZipArchiveUtil.extract(archive, entry, new File(staging, s"${dir.getName}_$name"))
            Files.write(
              new File(staging, SourceFile).toPath,
              s"${source.path}\n${source.size}\n${source.modified}\n".getBytes("UTF-8"))
            // another process may have cached the same graph first
            if (!staging.renameTo(dir) && sourceOf(dir).isEmpty)
              logger.info(s"Could not move $staging to $dir")
          } finally FileUtils.deleteQuietly(staging)
        case _ =>
      }
    finally archive.close()
  }
}
