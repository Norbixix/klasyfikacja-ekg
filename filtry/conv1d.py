from myhdl import Signal, always, always_comb, always_seq, block, intbv

INPUT_SIZE = 187
FILTERS = 16
KERNEL_SIZE = 7
STRIDE = 2
PADDING = 3
POSITIONS = 94
OUTPUT_SIZE = POSITIONS * FILTERS


def ports():
    return {
        "clock": Signal(False),
        "reset": Signal(False),
        "input_valid": Signal(False),
        "input_ready": Signal(False),
        "sample_in": Signal(intbv(0, min=-128, max=128)),
        "output_valid": Signal(False),
        "value_out": Signal(intbv(0, min=-(2**31), max=2**31)),
        "done": Signal(False),
    }


@block
def conv1d(clock, reset, input_valid, input_ready, sample_in,
           output_valid, value_out, done, weights, biases):
    """First Conv1D layer. Output order is position, then filter."""
    samples = [Signal(intbv(0, min=-128, max=128)) for _ in range(INPUT_SIZE)]
    calculating = Signal(False)
    write_index = Signal(intbv(0, min=0, max=INPUT_SIZE))
    position = Signal(intbv(0, min=0, max=POSITIONS))
    channel = Signal(intbv(0, min=0, max=FILTERS))
    tap = Signal(intbv(0, min=0, max=KERNEL_SIZE))
    accumulator = Signal(intbv(0, min=-(2**31), max=2**31))

    @always_comb
    def ready():
        input_ready.next = not calculating and not reset

    @always(clock.posedge)
    def store_sample():
        if input_valid and input_ready:
            samples[write_index].next = sample_in

    @always_seq(clock.posedge, reset=None)
    def compute():
        output_valid.next = False
        done.next = False
        if reset:
            calculating.next = False
            write_index.next = 0
            position.next = 0
            channel.next = 0
            tap.next = 0
            accumulator.next = 0
            value_out.next = 0
        elif calculating:
            sample_index = STRIDE * int(position) + int(tap) - PADDING
            sample = intbv(0, min=-128, max=128)
            if 0 <= sample_index and sample_index < INPUT_SIZE:
                sample[:] = samples[sample_index]

            previous_sum = int(accumulator)
            if tap == 0:
                previous_sum = biases[int(channel)]
            weight = intbv(0, min=-128, max=128)
            weight[:] = weights[KERNEL_SIZE * int(channel) + int(tap)]
            total = previous_sum + sample * weight
            accumulator.next = total

            if tap == KERNEL_SIZE - 1:
                value_out.next = 0
                if total > 0:
                    value_out.next = total
                output_valid.next = True
                tap.next = 0
                if channel == FILTERS - 1:
                    channel.next = 0
                    if position == POSITIONS - 1:
                        position.next = 0
                        calculating.next = False
                        done.next = True
                    else:
                        position.next = position + 1
                else:
                    channel.next = channel + 1
            else:
                tap.next = tap + 1
        elif input_valid and input_ready:
            if write_index == INPUT_SIZE - 1:
                write_index.next = 0
                calculating.next = True
            else:
                write_index.next = write_index + 1

    return ready, store_sample, compute


@block
def max_pool2(clock, reset, input_valid, input_done, value_in,
              output_valid, value_out, done):
    """MaxPooling1D(2), with 16 filters interleaved at each position."""
    first_values = [Signal(intbv(0, min=-(2**31), max=2**31)) for _ in range(FILTERS)]
    channel = Signal(intbv(0, min=0, max=FILTERS))
    second_position = Signal(False)

    @always_seq(clock.posedge, reset=None)
    def pool():
        output_valid.next = False
        done.next = False
        if reset:
            channel.next = 0
            second_position.next = False
            value_out.next = 0
        elif input_valid:
            if second_position:
                previous = first_values[channel]
                if value_in > previous:
                    value_out.next = value_in
                else:
                    value_out.next = previous
                output_valid.next = True
                done.next = input_done
            else:
                first_values[channel].next = value_in

            if channel == FILTERS - 1:
                channel.next = 0
                second_position.next = not second_position
            else:
                channel.next = channel + 1

    return pool


@block
def conv1d_pool(clock, reset, input_valid, input_ready, sample_in,
                output_valid, value_out, done, weights, biases):
    conv_valid = Signal(False)
    conv_done = Signal(False)
    conv_value = Signal(intbv(0, min=-(2**31), max=2**31))

    convolution = conv1d(clock, reset, input_valid, input_ready, sample_in,
                         conv_valid, conv_value, conv_done, weights, biases)
    pooling = max_pool2(clock, reset, conv_valid, conv_done, conv_value,
                        output_valid, value_out, done)
    return convolution, pooling
