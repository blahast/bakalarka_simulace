# Default target
all:
	cmake --build build -j4

# Configure the project
configure:
	cmake -S . -B build \
		-DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
		-DCMAKE_PREFIX_PATH="/opt/openrobots" \
		-DBUILD_TESTING=OFF \
		-DBUILD_PYTHON_INTERFACE=OFF

# Configure for profiling/debugging with optimizations
configure-prof:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS_RELWITHDEBINFO="-O3 -g -DNDEBUG -march=native"

# Clean the build directory
clean:
	cmake --build build --target clean

# Run the executable
run: all
	./build/run