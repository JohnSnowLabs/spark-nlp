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

import org.apache.commons.io.FileUtils
import org.apache.spark.SparkEnv
import org.slf4j.{Logger, LoggerFactory}

import java.io.File
import java.net.JarURLConnection
import java.nio.file.{Files, StandardCopyOption}
import java.util.Locale
import scala.jdk.CollectionConverters._
import scala.util.control.NonFatal

/** Extracts the ONNX Runtime CPU libraries once per machine and points ONNX Runtime at them.
  *
  * By default ONNX Runtime copies its native libraries into a new temporary folder in every JVM.
  * Must run before any ONNX Runtime class is initialized. Builds with other libraries (GPU) and
  * users who set `onnxruntime.native.path` themselves are left alone.
  */
private[onnx] object OnnxNativeLibraries {

  private val logger: Logger = LoggerFactory.getLogger("OnnxNativeLibraries")

  private val NativePathProperty = "onnxruntime.native.path"
  private[onnx] def isLocalMode: Boolean =
    Option(SparkEnv.get).map(_.conf.get("spark.master", "")).exists(_.matches("local(\\[.*)?"))

  private val Libraries = Seq("onnxruntime", "onnxruntime4j_jni").map(System.mapLibraryName)

  @volatile private var done = false

  def ensure(): Unit = if (!done && isLocalMode) synchronized {
    if (!done) {
      try setUp()
      catch {
        case NonFatal(e) => logger.info(s"Keeping ONNX Runtime's own library loading: $e")
      }
      done = true
    }
  }

  private def platform: Option[String] = {
    val os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT) match {
      case n if n.contains("mac") || n.contains("darwin") => Some("osx")
      case n if n.contains("linux") => Some("linux")
      case n if n.contains("win") => Some("win")
      case _ => None
    }
    val arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT) match {
      case "amd64" | "x86_64" => Some("x64")
      case "aarch64" | "arm64" => Some("aarch64")
      case _ => None
    }
    for (o <- os; a <- arch) yield s"$o-$a"
  }

  private def setUp(): Unit =
    if (System.getProperty(NativePathProperty) == null)
      for (cache <- OnnxModelCache.folder; p <- platform) {
        val prefix = s"ai/onnxruntime/native/$p/"
        Option(getClass.getClassLoader.getResource(prefix + Libraries.head))
          .map(_.openConnection())
          .collect { case connection: JarURLConnection => connection.getJarFile }
          .foreach { jar =>
            val entries = jar
              .entries()
              .asScala
              .filter(e =>
                !e.isDirectory && e.getName.startsWith(prefix) && !e.getName.contains(".dSYM"))
              .toList
            if (entries.map(e => new File(e.getName).getName).sorted == Libraries.sorted) {
              val fingerprint = entries.sortBy(_.getName).map(e => f"${e.getCrc}%08x").mkString
              val root = new File(cache, "native")
              val dir = new File(root, s"$p-$fingerprint")
              if (!Libraries.forall(l => new File(dir, l).isFile))
                extract(jar, entries, root, dir)
              System.setProperty(NativePathProperty, dir.getAbsolutePath)
            }
          }
      }

  private def extract(
      jar: java.util.jar.JarFile,
      entries: List[java.util.zip.ZipEntry],
      root: File,
      dir: File): Unit = {
    root.mkdirs()
    val staging = Files.createTempDirectory(root.toPath, "native.tmp").toFile
    try {
      entries.foreach { e =>
        val in = jar.getInputStream(e)
        try Files.copy(in, new File(staging, new File(e.getName).getName).toPath)
        finally in.close()
      }
      try Files.move(staging.toPath, dir.toPath, StandardCopyOption.ATOMIC_MOVE)
      catch {
        case NonFatal(_) if Libraries.forall(l => new File(dir, l).isFile) =>
      }
    } finally FileUtils.deleteQuietly(staging)
  }
}
