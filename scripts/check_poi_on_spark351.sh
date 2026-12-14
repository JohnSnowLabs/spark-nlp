#!/usr/bin/env bash
# Reads a .docx, .pptx and .xlsx with an assembly jar on Spark 3.5.1, with Spark's own jars
# first on the classpath. Spark 3.5.1 ships commons-io 2.13.0 and commons-compress 1.23.0,
# which are too old for Apache POI, so this fails unless the assembly shades them
# (SPARKNLP-1460).
#
# Usage: scripts/check_poi_on_spark351.sh target/scala-2.12/spark-nlp-assembly-*.jar
# Needs: java and javac (8+), and coursier (`cs`) to fetch Spark 3.5.1.
set -euo pipefail

ASSEMBLY=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
RESOURCES=$(cd "$(dirname "$0")/../src/test/resources/reader" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

SPARK_CP=$(cs fetch --classpath \
  org.apache.spark:spark-sql_2.12:3.5.1 org.apache.spark:spark-mllib_2.12:3.5.1)
CP="$SPARK_CP:$ASSEMBLY"

cat > "$WORK/CheckPoi.java" <<'EOF'
import com.johnsnowlabs.reader.SparkNLPReader;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

public class CheckPoi {
  public static void main(String[] args) {
    SparkSession spark = SparkSession.builder().master("local[1]").getOrCreate();
    spark.sparkContext().setLogLevel("ERROR");
    SparkNLPReader reader = new SparkNLPReader(new java.util.HashMap<>(), new java.util.HashMap<>());
    String dir = args[0];
    boolean ok = check("docx", reader.doc(dir + "/doc/fake_table.docx"), "doc")
        & check("pptx", reader.ppt(dir + "/ppt/fake-power-point-table.pptx"), "ppt")
        & check("xlsx", reader.xls(dir + "/xls/vodafone.xlsx"), "xls");
    spark.stop();
    System.exit(ok ? 0 : 1);
  }

  static boolean check(String name, Dataset<Row> df, String column) {
    Dataset<Row> elements = df.selectExpr("explode(" + column + ") as e");
    long total = elements.count();
    // ElementType.ERROR is "Error"
    java.util.List<Row> errors = elements.where("e.elementType = 'Error'").selectExpr("e.content").collectAsList();
    boolean ok = total > 0 && errors.isEmpty();
    System.out.println(name + ": " + (ok ? "OK, " + total + " elements" : "FAIL " + errors));
    return ok;
  }
}
EOF

javac -cp "$CP" -d "$WORK" "$WORK/CheckPoi.java"
java -cp "$WORK:$CP" CheckPoi "$RESOURCES"
