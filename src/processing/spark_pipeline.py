from pyspark.sql import SparkSession
from pyspark.sql.functions import col


class SparkPipeline:
    """
    Basic Spark streaming pipeline for reading events from Kafka.
    """

    def __init__(
        self,
        app_name: str = "CybersecurityAnomalyDetection",
        kafka_bootstrap_servers: str = "localhost:9092",
        kafka_topic: str = "auth-events",
    ):
        self.app_name = app_name
        self.kafka_bootstrap_servers = kafka_bootstrap_servers
        self.kafka_topic = kafka_topic
        self.spark = None

    def create_spark_session(self) -> SparkSession:
        """
        Create and return a Spark session.
        """
        self.spark = (
            SparkSession.builder
            .appName(self.app_name)
            .getOrCreate()
        )
        return self.spark

    def read_from_kafka(self):
        """
        Read streaming data from Kafka topic.
        """
        if self.spark is None:
            self.create_spark_session()

        df = (
            self.spark.readStream
            .format("kafka")
            .option("kafka.bootstrap.servers", self.kafka_bootstrap_servers)
            .option("subscribe", self.kafka_topic)
            .option("startingOffsets", "latest")
            .load()
        )

        return df

    def parse_kafka_value(self, kafka_df):
        """
        Convert Kafka value from binary to string.
        """
        parsed_df = kafka_df.select(
            col("key").cast("string").alias("key"),
            col("value").cast("string").alias("value"),
            col("topic"),
            col("partition"),
            col("offset"),
            col("timestamp"),
        )
        return parsed_df

    def write_to_console(self, df):
        """
        Write stream to console for testing.
        """
        query = (
            df.writeStream
            .format("console")
            .outputMode("append")
            .option("truncate", "false")
            .start()
        )
        return query


if __name__ == "__main__":
    pipeline = SparkPipeline()
    kafka_df = pipeline.read_from_kafka()
    parsed_df = pipeline.parse_kafka_value(kafka_df)
    query = pipeline.write_to_console(parsed_df)
    query.awaitTermination()