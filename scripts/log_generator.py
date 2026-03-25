"""CLI entry point for the UBA synthetic log generator.

Run inside the Docker app container::

    docker-compose exec app python /app/scripts/log_generator.py \\
        --users 50 --duration 300 --anomaly-rate 0.05

Uses KAFKA_BOOTSTRAP_SERVERS_INTERNAL and DATA_RAW_PATH from the
container environment (set via docker-compose.yml / .env).
"""

import argparse
import logging
import os
import sys

from src.ingestion.log_generator import CertAdapter, LogGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="UBA synthetic log generator — publishes events to Kafka",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── synthetic (default mode) ─────────────────────────────────────────────
    syn = subparsers.add_parser(
        "synthetic",
        help="Generate synthetic events from simulated users.",
    )
    syn.add_argument(
        "--users",
        type=int,
        default=50,
        help="Number of synthetic users to simulate.",
    )
    syn.add_argument(
        "--duration",
        type=int,
        default=300,
        help="Wall-clock seconds to run for.",
    )
    syn.add_argument(
        "--anomaly-rate",
        type=float,
        default=0.05,
        dest="anomaly_rate",
        help="Fraction of sessions that are anomalous (0.0–1.0).",
    )
    syn.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducible output (optional).",
    )

    # ── cert (CERT r4.2 adapter) ─────────────────────────────────────────────
    cert = subparsers.add_parser(
        "cert",
        help="Stream CERT r4.2 CSV files to Kafka (Phase 7+ only).",
    )
    cert.add_argument(
        "--salt",
        type=str,
        default="cert-r42",
        help="Pseudonymization salt for CERT usernames.",
    )

    return parser


def main() -> None:
    """Parse CLI arguments and dispatch to the correct generator.

    Reads Kafka and data-path config exclusively from environment variables:
    - KAFKA_BOOTSTRAP_SERVERS_INTERNAL (default: kafka:29092)
    - DATA_RAW_PATH (default: /app/data/raw)
    - CERT_DATA_PATH (default: /app/data/raw/cert)
    """
    parser = _build_parser()
    args = parser.parse_args()

    kafka_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS_INTERNAL", "kafka:29092")
    data_raw_path = os.getenv("DATA_RAW_PATH", "/app/data/raw")

    match args.command:
        case "synthetic":
            logger.info(
                "Starting synthetic generator: users=%d duration=%ds "
                "anomaly_rate=%.2f seed=%s",
                args.users,
                args.duration,
                args.anomaly_rate,
                args.seed,
            )
            generator = LogGenerator(
                num_users=args.users,
                duration_seconds=args.duration,
                anomaly_rate=args.anomaly_rate,
                kafka_bootstrap_servers=kafka_servers,
                data_raw_path=data_raw_path,
                rng_seed=args.seed,
            )
            generator.run()

        case "cert":
            cert_path = os.getenv("CERT_DATA_PATH", "/app/data/raw/cert")
            logger.info("Starting CERT adapter: cert_path=%s", cert_path)
            adapter = CertAdapter(
                cert_data_path=cert_path,
                kafka_bootstrap_servers=kafka_servers,
                pseudonym_salt=args.salt,
            )
            adapter.run()

    logger.info("Done.")


if __name__ == "__main__":
    main()
