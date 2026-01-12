import os
import sys
import time
import torch
import shutil
import tempfile
from unittest.mock import MagicMock, patch
import torch.distributed as dist
from torch.multiprocessing import Process

from checkpoint_engine.ps import ParameterServer
from checkpoint_engine.device_utils import DeviceManager

# Mock P2PStore for testing without RDMA hardware
class MockP2PStore:
    def __init__(self, device_manager):
        self.device = "mock_device"
        self.addr = "mock_addr:1234"
        self.registry = {}

    def register_named_tensors(self, named_tensors):
        self.registry.update(named_tensors)
        return 0 # success

    def batch_transfer_sync_read(self, target_hostname, buf_ptrs, remote_ptrs, lens):
        # In a real mock, we might want to copy data if we are in shared process memory,
        # but here we just verify the call.
        # Since we are in different processes, we can't easily access the other process's memory 
        # without shared memory or real IPC.
        # For this test, we trust that if this is called with correct args, it works (as p2p logic is tested in mooncake/p2p_store tests).
        # We focus on the coordination logic.
        return 0

def run_rank(rank, world_size, temp_dir):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    # Patch P2PStore in ps module
    with patch("checkpoint_engine.ps.P2PStore", side_effect=MockP2PStore):
        ps = ParameterServer(auto_pg=True, gpu_count=world_size) # Mock gpu count to avoid hardware check issues if needed
        
        # Override device_manager logic if needed, but let's try to run with what we have.
        # If no GPU, ps might fail on device_module.
        # We might need to mock DeviceManager too if running on CPU-only machine? 
        # Assuming the test env has some GPU capability or we can run CPU-only if we mock 'cuda' checks.
        
        checkpoint_name = "test_p2p"
        
        # specific file for this test
        safetensors_file = os.path.join(temp_dir, "model.safetensors")
        
        # Only rank 0 reads file, but for simulation, we create the file once.
        # But 'register_checkpoint' logic in ps.py:
        # If rank 0, calls _register_checkpoint -> reads file.
        # If rank > 0, does NOT read file.
        
        # We need to verify that Rank 0 actually loaded data, and Rank 1 allocated buffers.
        # (And ideally calling batch_transfer, but MockP2PStore handles that).
        
        import safetensors.torch
        if rank == 0:
             # Create a dummy file
             tensors = {"t1": torch.randn(10, 10), "t2": torch.randn(20)}
             safetensors.torch.save_file(tensors, safetensors_file)
        
        # Barrier to wait for file creation
        dist.barrier() 
        
        try:
            ps.register_checkpoint(
                checkpoint_name, 
                files=[safetensors_file], 
                use_initial_p2p=True,
                use_inplace_pin_memory=False # Simpler for test
            )
            
            # Verify internal state
            assert checkpoint_name in ps._memory_pool
            buffers = ps._memory_pool[checkpoint_name]
            assert len(buffers) > 0
            
            if rank == 0:
                print(f"Rank {rank}: Loaded {len(buffers)} buffers data.")
            else:
                print(f"Rank {rank}: Allocated {len(buffers)} buffers metadata.")
                # In real scenario, buffer content would be transferred. 
                # Here buffer content is empty/random because MockP2PStore didn't copy.
            
            # Additional check:
            # We can spy on MockP2PStore to see if batch_transfer_sync_read was called on Rank 1
            # But relying on print/logs is easier for multiprocessing check.
            
        except Exception as e:
            print(f"Rank {rank} failed: {e}")
            raise e
        finally:
            ps.unregister_checkpoint(checkpoint_name)
            # Cleanup process group implicit in ps destruction or auto_pg

def test_p2p_loading_coordination():
    world_size = 2
    temp_dir = tempfile.mkdtemp()
    try:
        processes = []
        for rank in range(world_size):
            p = Process(target=run_rank, args=(rank, world_size, temp_dir))
            p.start()
            processes.append(p)
        
        for p in processes:
            p.join()
            assert p.exitcode == 0
            
    finally:
        shutil.rmtree(temp_dir)

if __name__ == "__main__":
    # Manually run test function if executed as script
    try:
        test_p2p_loading_coordination()
        print("Test passed!")
    except Exception as e:
        print(f"Test failed: {e}")
        sys.exit(1)
