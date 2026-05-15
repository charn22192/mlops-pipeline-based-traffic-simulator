# monitoring/monitor.py

import pandas as pd
import time
import subprocess
import datetime


# --------------------------------------------------
# Monitoring Configuration
# --------------------------------------------------

# Queue threshold for drift detection
THRESHOLD = 100

# Monitoring interval
# 240 seconds = 4 minutes
CHECK_INTERVAL = 240


# --------------------------------------------------
# Startup Messages
# --------------------------------------------------
print("Smart Traffic Monitoring Started...")

print(
    f"Drift Threshold = {THRESHOLD}"
)

print(
    f"Monitoring Interval = "
    f"{CHECK_INTERVAL // 60} minutes"
)


# --------------------------------------------------
# Continuous Monitoring Loop
# --------------------------------------------------
while True:

    try:

        print("\n" + "=" * 50)

        # Current Time
        current_time = datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        print(
            f"Monitoring Time: "
            f"{current_time}"
        )

        # ------------------------------------------
        # Read Traffic Logs
        # ------------------------------------------
        df = pd.read_csv(
            "logs/traffic_log.csv"
        )

        # Get latest 50 records
        recent = df.tail(50)

        # ------------------------------------------
        # Queue Statistics
        # ------------------------------------------
        avg_queue = recent[
            "total_queue"
        ].mean()

        max_queue = recent[
            "total_queue"
        ].max()

        min_queue = recent[
            "total_queue"
        ].min()

        # ------------------------------------------
        # Print Monitoring Metrics
        # ------------------------------------------
        print(
            f"Average Queue = "
            f"{avg_queue:.2f}"
        )

        print(
            f"Max Queue = "
            f"{max_queue}"
        )

        print(
            f"Min Queue = "
            f"{min_queue}"
        )

        # ------------------------------------------
        # Drift Detection
        # ------------------------------------------
        if avg_queue > THRESHOLD:

            print(
                "\nTraffic Drift Detected"
            )

            print(
                "Automatic Retraining Started..."
            )

            # --------------------------------------
            # Run Retraining
            # --------------------------------------
            subprocess.run([
                "python",
                "train.py",
                "--config",
                "configs/retrain.yaml"
            ])

            print(
                "\nRetraining Completed"
            )

        else:

            print(
                "\nSystem Stable"
            )

        # ------------------------------------------
        # Wait Before Next Check
        # ------------------------------------------
        print(
            f"\nNext monitoring check in "
            f"{CHECK_INTERVAL // 60} minutes..."
        )

        time.sleep(CHECK_INTERVAL)

    # --------------------------------------------------
    # Error Handling
    # --------------------------------------------------
    except Exception as e:

        print("\nMonitoring Error")

        print(e)

        print(
            "\nRetrying in 30 seconds..."
        )

        time.sleep(30)