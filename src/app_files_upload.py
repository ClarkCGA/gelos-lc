#!/usr/bin/env python
# coding: utf-8

import os
from pathlib import Path

import boto3
from dotenv import load_dotenv
import typer

load_dotenv()

app = typer.Typer()


@app.command()
def upload(
    processed_data_dir: Path = typer.Option(
        Path("/app/data/processed"), help="Processed data directory"
    ),
    interim_data_dir: Path = typer.Option(
        Path("/app/data/interim"), help="Interim data directory"
    ),
    data_version: str = typer.Option("v0.50.1", help="Data version string"),
    bucket: str = typer.Option("gelos-fm", help="Target S3 bucket name"),
):
    # Unset values pass None, letting boto3 fall back to its default
    # credential chain (~/.aws/credentials, instance profile, etc.)
    s3_client = boto3.client(
        "s3",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("AWS_SECRET_KEY"),
        region_name=os.getenv("AWS_REGION"),
    )

    app_files_dir = processed_data_dir / data_version / "app_files"
    json_dir = app_files_dir / "json"
    pmtiles_dir = app_files_dir / "pmtiles"
    config_dir = app_files_dir / "config"

    def upload_dir(local_dir: Path, prefix: str):
        if not local_dir.exists():
            typer.echo(f"WARNING: {local_dir} does not exist, skipping {prefix}/ uploads")
            return
        for p in sorted(local_dir.glob("*")):
            if not p.is_file():
                continue
            key = f"{prefix}/{p.name}"
            s3_client.upload_file(str(p), bucket, key)
            typer.echo(f"Uploaded {p} -> s3://{bucket}/{key}")

    upload_dir(json_dir, "json")
    upload_dir(pmtiles_dir, "pmtiles")
    upload_dir(config_dir, "config")

    # chip footprints as GeoJSON, for users who want the raw polygons rather than PMTiles
    geojson_path = interim_data_dir / data_version / "gelos_app_chip_tracker.geojson"
    if geojson_path.exists():
        key = "geojson/gelos_chip_tracker.geojson"
        s3_client.upload_file(
            str(geojson_path), bucket, key, ExtraArgs={"ContentType": "application/geo+json"}
        )
        typer.echo(f"Uploaded {geojson_path} -> s3://{bucket}/{key}")
    else:
        typer.echo(f"WARNING: {geojson_path} does not exist, skipping geojson upload")


if __name__ == "__main__":
    app()
