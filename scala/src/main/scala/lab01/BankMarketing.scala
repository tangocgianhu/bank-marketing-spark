package lab01

import org.apache.spark.ml.{Pipeline, PipelineModel, PipelineStage}
import org.apache.spark.ml.classification.{LogisticRegression, LogisticRegressionModel}
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.ml.feature.{OneHotEncoder, StringIndexer, VectorAssembler}
import org.apache.spark.ml.tuning.{CrossValidator, ParamGridBuilder}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types.{NumericType, StringType}

/**
  * Lab 01 - Bank Marketing.
  *
  * Usage: sbt "run [dataPath] [outputDir]"
  * default dataPath = ../data/full.csv, outputDir = output
  */
object BankMarketing {

  private val econCols = Array("empVarRate", "consPriceIdx", "consConfIdx", "euribor3m", "nrEmployed")

  def readData(spark: SparkSession, path: String): DataFrame = {
    val df = spark.read
      .options(Map("header" -> "true", "delimiter" -> ";", "inferSchema" -> "true"))
      .csv(path)
    // the original UCI file uses dotted column names
    val renamed = Map("day_of_week" -> "dayOfWeek", "emp.var.rate" -> "empVarRate",
      "cons.price.idx" -> "consPriceIdx", "cons.conf.idx" -> "consConfIdx", "nr.employed" -> "nrEmployed")
    renamed.foldLeft(df) { case (d, (o, n)) => if (d.columns.contains(o)) d.withColumnRenamed(o, n) else d }
  }

  def numericColumns(df: DataFrame): Array[String] =
    df.schema.fields.filter(_.dataType.isInstanceOf[NumericType]).map(_.name)

  def categoricalColumns(df: DataFrame): Array[String] =
    df.schema.fields.filter(f => f.dataType == StringType && f.name != "y").map(_.name)

  /** Part 1: DataFrame questions. */
  def explore(df: DataFrame): Unit = {
    df.printSchema()
    df.show()

    df.groupBy("education").count().orderBy(desc("count")).show()
    df.groupBy("age").count().orderBy(desc("count")).show()
    df.withColumn("ageGroup", (floor(col("age") / 10) * 10).cast("int"))
      .groupBy("ageGroup").count().orderBy(desc("count")).show()

    df.select("age", "duration", "campaign", "euribor3m", "marital", "education").describe().show()

    println(s"numeric: ${numericColumns(df).mkString(", ")}")
    println(s"categorical: ${categoricalColumns(df).mkString(", ")}")
  }

  /** Part 2: step-by-step featurization, then the same steps as a pipeline. */
  def featurize(df0: DataFrame): Unit = {
    val maritalIndexer = new StringIndexer().setInputCol("marital").setOutputCol("maritalIndex")
    val df1 = maritalIndexer.fit(df0).transform(df0)
    df1.select("marital", "maritalIndex").show(5)

    val maritalEncoder = new OneHotEncoder().setInputCol("maritalIndex").setOutputCol("maritalVector")
    val df2 = maritalEncoder.fit(df1).transform(df1)
    df2.select("marital", "maritalVector").distinct().show(false)

    val educationIndexer = new StringIndexer().setInputCol("education").setOutputCol("educationIndex")
    val df3 = educationIndexer.fit(df2).transform(df2)
    val educationEncoder = new OneHotEncoder().setInputCol("educationIndex").setOutputCol("educationVector")
    val df4 = educationEncoder.fit(df3).transform(df3)

    val assembler = new VectorAssembler()
      .setInputCols(Array("age", "maritalVector", "educationVector"))
      .setOutputCol("vector")
    val df5 = assembler.transform(df4)
    df5.select("age", "marital", "education", "vector").show(5, false)

    val labelIndexer = new StringIndexer().setInputCol("y").setOutputCol("label")
    val numericAssembler = new VectorAssembler().setInputCols(numericColumns(df0)).setOutputCol("features")
    val pipeline = new Pipeline().setStages(Array(maritalIndexer, maritalEncoder, educationIndexer,
      educationEncoder, assembler, labelIndexer, numericAssembler))
    val df7 = pipeline.fit(df0).transform(df0)
    df7.select("vector", "label", "features").show(5, false)
  }

  /** Index + one-hot the categorical columns, assemble with the numeric ones, then logistic regression. */
  def buildPipeline(catCols: Array[String], numCols: Array[String], lr: LogisticRegression): Pipeline = {
    val idxCols = catCols.map(_ + "Index")
    val vecCols = catCols.map(_ + "Vector")
    val catStages: Array[PipelineStage] =
      if (catCols.isEmpty) Array.empty
      else Array(
        new StringIndexer().setInputCols(catCols).setOutputCols(idxCols).setHandleInvalid("keep"),
        new OneHotEncoder().setInputCols(idxCols).setOutputCols(vecCols)
      )
    val stages = catStages ++ Array[PipelineStage](
      new StringIndexer().setInputCol("y").setOutputCol("label"),
      new VectorAssembler().setInputCols(numCols ++ vecCols).setOutputCol("features"),
      lr
    )
    new Pipeline().setStages(stages)
  }

  def main(args: Array[String]): Unit = {
    val dataPath = if (args.length > 0) args(0) else "../data/full.csv"
    val outputDir = if (args.length > 1) args(1) else "output"

    val spark = SparkSession.builder().appName("bank-marketing").master("local[4]").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    val df = readData(spark, dataPath).cache()
    println(s"${df.count()} rows")

    explore(df)
    featurize(df)

    // 3. classification
    val numCols = numericColumns(df)
    val catCols = categoricalColumns(df)
    val Array(training, test) = df.randomSplit(Array(0.8, 0.2), seed = 1234L)
    training.cache()

    val lr = new LogisticRegression().setMaxIter(100).setRegParam(0.01).setElasticNetParam(0.0)
    val pipeline = buildPipeline(Array("marital", "education"), numCols, lr)
    val model = pipeline.fit(training)
    model.write.overwrite().save(s"$outputDir/lr-pipeline")
    PipelineModel.load(s"$outputDir/lr-pipeline")

    val trainPred = model.transform(training)
    trainPred.select("label", "features", "prediction").show(10, false)

    val lrModel = model.stages.last.asInstanceOf[LogisticRegressionModel]
    val summary = lrModel.binarySummary
    val history = summary.objectiveHistory
    println(s"iterations = ${summary.totalIterations}")
    println(s"objective history: ${history.map(v => f"$v%.5f").mkString(", ")}")

    // 4. evaluation
    val aucEvaluator = new BinaryClassificationEvaluator().setMetricName("areaUnderROC")
    val f1Evaluator = new MulticlassClassificationEvaluator()
      .setMetricName("fMeasureByLabel").setMetricLabel(1.0)

    var testPred = model.transform(test)
    println(f"train AUC = ${aucEvaluator.evaluate(trainPred)}%.4f")
    println(f"test AUC = ${aucEvaluator.evaluate(testPred)}%.4f")
    println(f"test F1 (yes) at threshold 0.5 = ${f1Evaluator.evaluate(testPred)}%.4f")

    val fMeasure = summary.fMeasureByThreshold
    val best = fMeasure.orderBy(desc("F-Measure")).head()
    val bestThreshold = best.getDouble(0)
    println(f"max F-measure = ${best.getDouble(1)}%.4f at threshold $bestThreshold%.4f")
    fMeasure.coalesce(1).write.mode("overwrite").option("header", "true").csv(s"$outputDir/f-measure")

    lrModel.setThreshold(bestThreshold)
    testPred = model.transform(test)
    println(f"test F1 (yes) at threshold $bestThreshold%.3f = ${f1Evaluator.evaluate(testPred)}%.4f")

    // 5-fold cross-validation on the training set
    val cvLr = new LogisticRegression().setMaxIter(100)
    val paramGrid = new ParamGridBuilder()
      .addGrid(cvLr.regParam, Array(0.0, 0.001, 0.01, 0.1))
      .addGrid(cvLr.elasticNetParam, Array(0.0, 0.5))
      .build()
    val cv = new CrossValidator()
      .setEstimator(buildPipeline(Array("marital", "education"), numCols, cvLr))
      .setEstimatorParamMaps(paramGrid)
      .setEvaluator(aucEvaluator)
      .setNumFolds(5)
      .setSeed(1234L)
      .setParallelism(4)
    val cvModel = cv.fit(training)
    paramGrid.zip(cvModel.avgMetrics).sortBy(-_._2).foreach { case (params, auc) =>
      println(f"regParam = ${params(cvLr.regParam)}%-6s elasticNet = ${params(cvLr.elasticNetParam)}%-4s avgAUC = $auc%.4f")
    }
    println(f"best CV AUC = ${cvModel.avgMetrics.max}%.4f, test AUC = ${aucEvaluator.evaluate(cvModel.transform(test))}%.4f")

    // 5. other experiments
    val experiments = Seq(
      ("10 features", Array("job", "education", "housing"), Array("age", "duration") ++ econCols),
      ("all 20 features", catCols, numCols),
      ("all except duration", catCols, numCols.filter(_ != "duration"))
    )
    for ((name, cats, nums) <- experiments) {
      val m = buildPipeline(cats, nums, new LogisticRegression().setMaxIter(100).setRegParam(0.01)).fit(training)
      val pred = m.transform(test)
      println(f"$name%-22s test AUC = ${aucEvaluator.evaluate(pred)}%.4f")
    }

    spark.stop()
  }
}
