#!/bin/bash

# Monitor training progress
echo "=== Training Monitor ==="
echo ""

while true; do
    clear
    echo "=== Training Progress Monitor ==="
    echo "Time: $(date '+%H:%M:%S')"
    echo ""
    
    # Check if process is running
    if pgrep -f "train_image_encoder.py" > /dev/null; then
        echo "✅ Training is RUNNING"
    else
        echo "❌ Training is NOT running"
    fi
    echo ""
    
    # Show last 15 lines of log
    echo "--- Last 15 lines of log ---"
    tail -15 /tmp/training_clean.log 2>/dev/null || echo "No log file yet"
    echo ""
    
    # Extract progress if available
    progress=$(tail -1 /tmp/training_clean.log 2>/dev/null | grep -oE '[0-9]+%' | tail -1)
    if [ ! -z "$progress" ]; then
        echo "📊 Progress: $progress"
    fi
    
    echo ""
    echo "Press Ctrl+C to stop monitoring (training will continue)"
    sleep 10
done
