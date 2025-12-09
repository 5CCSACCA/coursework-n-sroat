import pytest

exit_code = pytest.main([
    "-v",
    "test_scripts/test_api.py",
    "test_scripts/test_yolo_worker.py",
    "test_scripts/test_bitnet_worker.py"    
])

if exit_code == 0:
    print("\nAll tests passed!")
else:
    print("\nSome tests failed.")
