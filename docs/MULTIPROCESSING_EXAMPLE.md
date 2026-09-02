# Multiprocessing for Sequence Generation

## Current Bottleneck
The `get_full_sequence()` function processes riders **sequentially** in a loop:
```python
for rider, year, tour in tqdm(riders.values, desc="Building sequences"):
    X_decoder_num, y_decoder, X_encoder_num, ... = get_num_sequence(...)
```

With 1000+ riders, this can take **10-30 minutes**. Each rider is independent, perfect for parallelization!

## Solution: Process in Parallel

### Code Changes to `sequences_image_encoder.py`

```python
from multiprocessing import Pool, cpu_count
from functools import partial

def process_single_rider(args, df, maxlen_num, maxlen_img, img, binary, y_encoder, num_cap, img_cap):
    """
    Process one rider - this function will run in parallel.
    Returns tuple of all data for that rider, or None if failed.
    """
    rider, year, tour = args
    try:
        if y_encoder:
            X_decoder_num, y_decoder, X_encoder_num_no_y, y_encoder_num, \
            X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls = \
                get_num_sequence(df, rider, year, tour, maxlen_num=maxlen_num, 
                               maxlen_img=maxlen_img, img=img, binary=binary, 
                               y_encoder=y_encoder, num_cap=num_cap, img_cap=img_cap)
        else:
            X_decoder_num, y_decoder, X_encoder_num, \
            X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls = \
                get_num_sequence(df, rider, year, tour, maxlen_num=maxlen_num, 
                               maxlen_img=maxlen_img, img=img, binary=binary, 
                               y_encoder=False, num_cap=num_cap, img_cap=img_cap)
        
        # Validation checks
        if len(X_encoder_img_ls) == 0:
            print(f'empty encoder img for {rider, year, tour}')
            return None
        
        if len(X_decoder_num) == 0:
            print(f'empty decoder num for {rider, year, tour}')
            return None
        
        if len(X_encoder_num) != len(X_encoder_img_ls):
            print(f'length mismatch for {rider, year, tour}')
            return None
        
        # Get images
        X_encoder_profile, X_encoder_finish, X_decoder_profile, X_decoder_finish = \
            get_encoder_image(X_decoder_img_ls, X_encoder_img_ls, y_encoder_img_ls)
        
        if len(X_encoder_num) != len(X_encoder_profile) != len(X_encoder_finish):
            print(f'profile/finish length mismatch for {rider, year, tour}')
            return None
        
        # Return all data for this rider
        if y_encoder:
            return {
                'X_decoder_num': X_decoder_num,
                'y_decoder': y_decoder,
                'X_encoder_num_no_y': X_encoder_num_no_y,
                'y_encoder_num': y_encoder_num,
                'X_decoder_profile': X_decoder_profile,
                'X_decoder_finish': X_decoder_finish,
                'X_encoder_profile': X_encoder_profile,
                'X_encoder_finish': X_encoder_finish,
                'y_img_encoder': y_encoder_img_ls
            }
        else:
            return {
                'X_decoder_num': X_decoder_num,
                'y_decoder': y_decoder,
                'X_encoder_num': X_encoder_num,
                'X_decoder_profile': X_decoder_profile,
                'X_decoder_finish': X_decoder_finish,
                'X_encoder_profile': X_encoder_profile,
                'X_encoder_finish': X_encoder_finish,
                'y_img_encoder': y_encoder_img_ls
            }
            
    except Exception as e:
        print(f"Error processing {rider, year, tour}: {e}")
        return None


def get_full_sequence_parallel(df, riders, maxlen_num, maxlen_img, img, binary, 
                               y_encoder, num_cap, img_cap, resnet, n_workers=None):
    """
    PARALLEL version of get_full_sequence using multiprocessing.
    
    Args:
        n_workers: Number of parallel workers (default: cpu_count() - 1)
    """
    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)  # Leave 1 CPU free
    
    print(f"\n{Fore.CYAN}Processing {len(riders)} riders with {n_workers} workers...{Style.RESET_ALL}")
    
    # Create partial function with fixed parameters
    process_func = partial(
        process_single_rider,
        df=df,
        maxlen_num=maxlen_num,
        maxlen_img=maxlen_img,
        img=img,
        binary=binary,
        y_encoder=y_encoder,
        num_cap=num_cap,
        img_cap=img_cap
    )
    
    # Process in parallel
    with Pool(n_workers) as pool:
        results = list(tqdm(
            pool.imap(process_func, riders.values),
            total=len(riders),
            desc="Building sequences"
        ))
    
    # Filter out None results (failed riders)
    results = [r for r in results if r is not None]
    print(f"{Fore.GREEN}✓ Successfully processed {len(results)}/{len(riders)} riders{Style.RESET_ALL}")
    
    # Aggregate results
    X_decoder_num_ls = [r['X_decoder_num'] for r in results]
    y_decoder_ls = [r['y_decoder'] for r in results]
    X_profile_decoder_ls = [r['X_decoder_profile'] for r in results]
    X_finish_decoder_ls = [r['X_decoder_finish'] for r in results]
    X_profile_encoder_ls = [r['X_encoder_profile'] for r in results]
    X_finish_encoder_ls = [r['X_encoder_finish'] for r in results]
    y_img_encoder_ls = [r['y_img_encoder'] for r in results]
    
    if y_encoder:
        X_encoder_num_no_y_ls = [r['X_encoder_num_no_y'] for r in results]
        y_encoder_num_ls = [r['y_encoder_num'] for r in results]
    else:
        X_encoder_num_ls = [r['X_encoder_num'] for r in results]
    
    # Convert to tensors (same as before)
    print(f"\n{Fore.YELLOW}Converting to tensors ({len(results)} sequences)...{Style.RESET_ALL}")
    
    X_decoder_num_ls = tf.ragged.stack(X_decoder_num_ls).to_tensor(default_value=-1000.)
    print(f"{Fore.GREEN}✓ Decoder num converted{Style.RESET_ALL}")
    
    y_decoder_ls = tf.ragged.stack(y_decoder_ls).to_tensor(default_value=-1000.)
    print(f"{Fore.GREEN}✓ Decoder y converted{Style.RESET_ALL}")
    
    if y_encoder:
        y_encoder_num_ls = tf.ragged.stack(y_encoder_num_ls).to_tensor(default_value=-1000.)
        print(f"{Fore.GREEN}✓ Encoder y converted{Style.RESET_ALL}")
        X_encoder_num_no_y_ls = tf.ragged.stack(X_encoder_num_no_y_ls).to_tensor(default_value=-1000.)
        print(f"{Fore.GREEN}✓ Encoder num (no y) converted{Style.RESET_ALL}")
    else:
        X_encoder_num_ls = tf.ragged.stack(X_encoder_num_ls).to_tensor(default_value=-1000.)
        print(f"{Fore.GREEN}✓ Encoder num converted{Style.RESET_ALL}")
    
    X_profile_decoder_ls = tf.ragged.stack(X_profile_decoder_ls).to_tensor(default_value=-1000.)
    print(f"{Fore.GREEN}✓ Profile decoder converted{Style.RESET_ALL}")
    
    X_finish_decoder_ls = tf.ragged.stack(X_finish_decoder_ls).to_tensor(default_value=-1000.)
    print(f"{Fore.GREEN}✓ Finish decoder converted{Style.RESET_ALL}")
    
    X_profile_encoder_ls = tf.ragged.stack(X_profile_encoder_ls).to_tensor(default_value=-1000.)
    print(f"{Fore.GREEN}✓ Profile encoder converted{Style.RESET_ALL}")
    
    X_finish_encoder_ls = tf.ragged.stack(X_finish_encoder_ls).to_tensor(default_value=-1000.)
    print(f"{Fore.GREEN}✓ Finish encoder converted{Style.RESET_ALL}")
    
    y_img_encoder_ls = tf.ragged.stack(y_img_encoder_ls).to_tensor(default_value=-1000.)
    
    if resnet:
        X_img_decoder_ls = resnet50.preprocess_input(X_img_decoder_ls)
        X_img_encoder_ls = resnet50.preprocess_input(X_img_encoder_ls)
    
    # Return same structure as original
    if y_encoder:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_no_y_ls.shape, 
              y_encoder_num_ls.shape, X_profile_decoder_ls.shape, X_finish_decoder_ls.shape, 
              X_profile_encoder_ls.shape, X_finish_encoder_ls.shape, y_img_encoder_ls.shape)
        return (X_decoder_num_ls, y_decoder_ls, X_encoder_num_no_y_ls, y_encoder_num_ls, 
                X_profile_decoder_ls, X_finish_decoder_ls, X_profile_encoder_ls, 
                X_finish_encoder_ls, y_img_encoder_ls)
    else:
        print(X_decoder_num_ls.shape, y_decoder_ls.shape, X_encoder_num_ls.shape,
              X_profile_decoder_ls.shape, X_finish_decoder_ls.shape, X_profile_encoder_ls.shape, 
              X_finish_encoder_ls.shape, y_img_encoder_ls.shape)
        return (X_decoder_num_ls, y_decoder_ls, X_encoder_num_ls, X_profile_decoder_ls, 
                X_finish_decoder_ls, X_profile_encoder_ls, X_finish_encoder_ls, y_img_encoder_ls)
```

## Usage

```python
# In your training script, replace:
X_decoder_num_ls, y_decoder_ls, ... = get_full_sequence(df, riders, ...)

# With:
X_decoder_num_ls, y_decoder_ls, ... = get_full_sequence_parallel(
    df, riders, 
    maxlen_num=maxlen_num, 
    maxlen_img=maxlen_img, 
    img=img, 
    binary=binary, 
    y_encoder=y_encoder, 
    num_cap=num_cap, 
    img_cap=img_cap,
    resnet=resnet,
    n_workers=6  # Optional: set number of workers (default: cpu_count() - 1)
)
```

## Expected Speedup

- **1 worker (current)**: 20 minutes for 1000 riders
- **6 workers (M1 Pro)**: ~4-5 minutes for 1000 riders (**4-5x faster**)
- **8 workers**: ~3-4 minutes (**5-6x faster**)

The speedup is not exactly linear because of:
1. Overhead from spawning processes
2. Shared data (DataFrame) serialization
3. Some I/O bottlenecks (MongoDB, disk)

But you should see **3-5x speedup** on your M1 Pro Mac!

## Important Notes

1. **MongoDB Connection**: Make sure MongoDB connection handling is thread-safe in `get_num_sequence()`
2. **Memory Usage**: Each worker loads a copy of the DataFrame - watch RAM usage
3. **Progress Bar**: `tqdm` with `pool.imap()` gives real-time progress
4. **Error Handling**: Failed riders return `None` and are filtered out (logged but don't crash)

## Alternative: ThreadPoolExecutor (Simpler)

If multiprocessing has issues with DataFrame serialization, use threads instead:

```python
from concurrent.futures import ThreadPoolExecutor, as_completed

def get_full_sequence_threaded(df, riders, ...):
    results = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(process_single_rider, (r, y, t), df, ...): (r, y, t)
            for r, y, t in riders.values
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result is not None:
                results.append(result)
    # ... rest same as above
```

Threads are easier (no pickling issues) but may be slower due to Python GIL.
For I/O-bound work (MongoDB, disk), threads work well!
