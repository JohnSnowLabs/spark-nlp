{%- capture title -%}
ModernBertForTokenClassification
{%- endcapture -%}

{%- capture description -%}
ModernBertForTokenClassification can load ModernBERT Models with a token classification head on top
(a linear layer on top of the hidden-states output) e.g. for Named-Entity-Recognition (NER) tasks.

Models are imported with `loadSavedModel` of the companion object from a Hugging Face
`ModernBertForTokenClassification` that was exported to ONNX. The folder has to contain the exported
`model.onnx` and an `assets` folder with the `tokenizer.json` of the model and a `labels.txt` (one label per
line, in the order of the ids of the model):
```
val tokenClassifier = ModernBertForTokenClassification.loadSavedModel("/path/to/export", spark)
  .setInputCols("token", "document")
  .setOutputCol("label")
```

Every token is encoded on its own with a leading space, the way the Hugging Face tokenizer encodes
pre-tokenized input (`is_split_into_words=True`, `add_prefix_space=True`). The label of a token is the label
predicted for its first sub-token.

The annotator tags the tokens of its `token` column, usually the ones of the Spark NLP `Tokenizer`, and sends
every sentence of its `document` column to the model on its own. Its tags can therefore differ from those of a
Hugging Face pipeline for the same text, which splits the words in another way or sees the whole document at
once.

**Note:** The annotator does not split long inputs into several windows. The sub-tokens of a sentence (or of
the document, if no sentence detector is used) that exceed `maxSentenceLength` (default `512`, at most `8192`)
are truncated and their tokens do not get a label, like in the other token classification annotators.

For available pretrained models please see the
[Models Hub](https://sparknlp.org/models?task=Named+Entity+Recognition).

For an example of how to export a Hugging Face model and import it, see
[HuggingFace ONNX in Spark NLP ModernBertForTokenClassification](https://github.com/JohnSnowLabs/spark-nlp/blob/master/examples/python/transformers/onnx/HuggingFace_ONNX_in_Spark_NLP_ModernBertForTokenClassification.ipynb).

To see which models are compatible and how to import them see
[Import Transformers into Spark NLP 🚀](https://github.com/JohnSnowLabs/spark-nlp/discussions/5669) and the
[ModernBertForTokenClassificationTestSpec](https://github.com/JohnSnowLabs/spark-nlp/blob/master/src/test/scala/com/johnsnowlabs/nlp/annotators/classifier/dl/ModernBertForTokenClassificationTestSpec.scala).

**Sources** :

[Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference](https://arxiv.org/abs/2412.13663)

[https://huggingface.co/answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)
{%- endcapture -%}

{%- capture input_anno -%}
DOCUMENT, TOKEN
{%- endcapture -%}

{%- capture output_anno -%}
NAMED_ENTITY
{%- endcapture -%}

{%- capture python_example -%}
import sparknlp
from sparknlp.base import *
from sparknlp.annotator import *
from pyspark.ml import Pipeline

documentAssembler = DocumentAssembler() \
    .setInputCol("text") \
    .setOutputCol("document")

tokenizer = Tokenizer() \
    .setInputCols(["document"]) \
    .setOutputCol("token")

tokenClassifier = ModernBertForTokenClassification.loadSavedModel("/path/to/export", spark) \
    .setInputCols(["token", "document"]) \
    .setOutputCol("label") \
    .setCaseSensitive(True)

pipeline = Pipeline().setStages([
    documentAssembler,
    tokenizer,
    tokenClassifier
])

data = spark.createDataFrame([["John Lenon was born in London and lived in Paris. My name is Sarah and I live in London"]]).toDF("text")
result = pipeline.fit(data).transform(data)

result.select("label.result").show(truncate=False)
+------------------------------------------------------------------------------------+
|result                                                                              |
+------------------------------------------------------------------------------------+
|[B-PER, I-PER, O, O, O, B-LOC, O, O, O, B-LOC, O, O, O, O, B-PER, O, O, O, O, B-LOC]|
+------------------------------------------------------------------------------------+
{%- endcapture -%}

{%- capture scala_example -%}
import spark.implicits._
import com.johnsnowlabs.nlp.base._
import com.johnsnowlabs.nlp.annotator._
import org.apache.spark.ml.Pipeline

val documentAssembler = new DocumentAssembler()
  .setInputCol("text")
  .setOutputCol("document")

val tokenizer = new Tokenizer()
  .setInputCols("document")
  .setOutputCol("token")

val tokenClassifier = ModernBertForTokenClassification.loadSavedModel("/path/to/export", spark)
  .setInputCols("token", "document")
  .setOutputCol("label")
  .setCaseSensitive(true)

val pipeline = new Pipeline().setStages(Array(
  documentAssembler,
  tokenizer,
  tokenClassifier
))

val data = Seq("John Lenon was born in London and lived in Paris. My name is Sarah and I live in London").toDF("text")
val result = pipeline.fit(data).transform(data)

result.select("label.result").show(false)
+------------------------------------------------------------------------------------+
|result                                                                              |
+------------------------------------------------------------------------------------+
|[B-PER, I-PER, O, O, O, B-LOC, O, O, O, B-LOC, O, O, O, O, B-PER, O, O, O, O, B-LOC]|
+------------------------------------------------------------------------------------+
{%- endcapture -%}

{%- capture api_link -%}
[ModernBertForTokenClassification](/api/com/johnsnowlabs/nlp/annotators/classifier/dl/ModernBertForTokenClassification)
{%- endcapture -%}

{%- capture python_api_link -%}
[ModernBertForTokenClassification](/api/python/reference/autosummary/sparknlp/annotator/classifier_dl/modernbert_for_token_classification/index.html#sparknlp.annotator.classifier_dl.modernbert_for_token_classification.ModernBertForTokenClassification)
{%- endcapture -%}

{%- capture source_link -%}
[ModernBertForTokenClassification](https://github.com/JohnSnowLabs/spark-nlp/tree/master/src/main/scala/com/johnsnowlabs/nlp/annotators/classifier/dl/ModernBertForTokenClassification.scala)
{%- endcapture -%}

{% include templates/anno_template.md
title=title
description=description
input_anno=input_anno
output_anno=output_anno
python_example=python_example
scala_example=scala_example
api_link=api_link
python_api_link=python_api_link
source_link=source_link
%}
