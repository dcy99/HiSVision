# === Configuration ===
BASE_DIR="/mnt/ozanmujde/hic/data/"
TRANSOFRMER_MODEL_PATH="/mnt/ozanmujde/hisvision/KTS_checkpoint.pth"
CHECKPOINT_PATH="$BASE_DIR/CLN_checkpoint.pth" # or use KTS_checkpoint.pth
LSTM_MODEL_PATH="/mnt/ozanmujde/hisvision/lstm_saved_model/lstm_KTS.pth"
PREDICT_CANDICATE_DIR="/mnt/ozanmujde/hisvision/matrix_5kb_sv_txt_intra_5kb"
PREDICT_OUTPUT_DIR="/mnt/ozanmujde/hisvision/matrix_5kb_sv_txt_intra_5kb_output"
# === Determine target directories ===
if [ -n "$1" ]; then
    HG_LIST=("$BASE_DIR/$1/")
else
    HG_LIST=("$BASE_DIR"/*/)
fi

# === Main Loop ===
for HG_DIR in "$BASE_DIR"/*/; do
    CELL_NAME=$(basename "$HG_DIR")
    # Find a .cool file directly in the folder (not in subfolders)
    COOL_FILE=$(find "$HG_DIR" -maxdepth 1 -type f -name "*.mcool" | head -n 1)

    # Skip if no .cool file is found
    if [ -z "$COOL_FILE" ]; then
        echo "No .cool file found in $HG_DIR, skipping..."
        continue
    fi

    INTRA_IMG="${HG_DIR}/${CELL_NAME}_intra_image_5000.png"

    echo "Processing $CELL_NAME..."

    # Generate intra contact matrix image if it doesn't exist
    # if [ ! -f "$INTRA_IMG" ]; then
    #     echo "Generating intra contact matrix image... $COOL_FILE"
    #     python plot_intra_img.py --cool_file "$COOL_FILE"
    # else
    #     echo "Intra image already exists: $INTRA_IMG"
    # fi

    # # # === Step 2: Find candidate SV regions from contact map image ===
    # echo "Finding candidate SV regions..."
    # echo "Base Directory: $MODEL_PATH"
    # python find_candicate_region.py \
    #     --img /mnt/ozanmujde/hisvision/matrix_5kb_intra_image_5000 \
    #     --model "$TRANSOFRMER_MODEL_PATH" \
    #     --output "$OUTPUT_DIR"

    # echo "Candidate SV regions found: $CANDICATE_DIR"    # === Step 3: Identify SV breakpoints ===
    # echo "Identifying SV breakpoints..."
    # python intra_find_breakpoint.py \
    #     --cool_file "$COOL_FILE" \
    #     --candicate_intra_list "$CANDICATE_DIR"

    # === Step 4: Predict and filter SVs ===
    echo "Predicting and filtering SVs..."
    python predict.py \
        --model "$LSTM_MODEL_PATH" \
        --candicate "$PREDICT_CANDICATE_DIR" \
        --output "$PREDICT_OUTPUT_DIR"

done
