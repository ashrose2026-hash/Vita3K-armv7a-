// Vita3K emulator project
// Copyright (C) 2026 Vita3K team
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along
// with this program; if not, write to the Free Software Foundation, Inc.,
// 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

#pragma once

#include <cpu/state.h>

#include <array>
#include <atomic>
#include <cstdint>

// Portable ARMv7-A / Thumb-2 interpreter backend implementing CPUState for
// host architectures where Dynarmic has no JIT backend (e.g. 32-bit ARM / armeabi-v7a).
class InterpreterCPU final : public CPUState {
public:
    InterpreterCPU(MemState &mem, SceUID thread_id, std::size_t processor_id, bool cpu_opt);
    ~InterpreterCPU() override;

    GuestExit run(RunMode mode) override;
    void request_stop() override;
    void clear_exclusive() override;

    uint32_t get_reg(uint8_t idx) override;
    void set_reg(uint8_t idx, uint32_t val) override;

    uint32_t get_cpsr() override;
    void set_cpsr(uint32_t val) override;

    uint32_t get_tpidruro() override;
    void set_tpidruro(uint32_t val) override;

    uint32_t get_tpidrurw() override;
    void set_tpidrurw(uint32_t val) override;

    float get_float_reg(uint8_t idx) override;
    void set_float_reg(uint8_t idx, float val) override;

    uint32_t get_fpscr() override;
    void set_fpscr(uint32_t val) override;

    CPUContext get_context() override;
    void set_context(const CPUContext &ctx) override;

    void set_log_code(bool log) override;
    void set_log_mem(bool log) override;
    bool get_log_mem() override;
    void invalidate_jit_cache(Address start, size_t length) override;

private:
    std::array<uint32_t, arm::CORE_REG_COUNT> regs{};
    std::array<uint32_t, arm::EXT_REG_WORDS> ext_regs{};
    uint32_t cpsr = arm::CPSR_MODE_USR;
    uint32_t fpscr = 0;
    uint32_t tpidruro = 0;
    uint32_t tpidrurw = 0;

    // Exclusive monitor reservation for LDREX/STREX
    bool exclusive_valid = false;
    uint32_t exclusive_addr = 0;
    uint32_t exclusive_val = 0;

    std::atomic<bool> stop_requested{ false };
    bool log_code = false;
    bool log_mem = false;
    bool cpu_opt = false;

    // Per-instruction execution result
    enum class StepResult : uint8_t {
        Continue,
        Import,
        Breakpoint,
        Fault,
        Undefined,
    };

    bool check_cond(uint32_t cond) const;
    bool in_it_block() const;
    uint32_t current_it_cond() const;
    void advance_it_state();

    void set_nz(uint32_t val);
    void set_nzc(uint32_t val, bool carry);
    void set_nzcv_add(uint32_t a, uint32_t b, uint32_t carry_in, uint32_t res);
    void set_nzcv_sub(uint32_t a, uint32_t b, uint32_t borrow_in, uint32_t res);

    uint32_t read_reg_pc_aware(uint32_t idx, uint32_t pc_offset) const;
    void write_reg_interwork(uint32_t idx, uint32_t val);
    void set_branch_target(uint32_t val);

    bool read_u8(uint32_t addr, uint8_t &out) const;
    bool read_u16(uint32_t addr, uint16_t &out) const;
    bool read_u32(uint32_t addr, uint32_t &out) const;
    bool write_u8(uint32_t addr, uint8_t val);
    bool write_u16(uint32_t addr, uint16_t val);
    bool write_u32(uint32_t addr, uint32_t val);

    StepResult step_arm(uint32_t pc);
    StepResult step_thumb(uint32_t pc);
    StepResult step_thumb16(uint32_t pc, uint16_t insn);
    StepResult step_thumb32(uint32_t pc, uint16_t hw1, uint16_t hw2);

    StepResult exec_arm_dp(uint32_t pc, uint32_t insn);
    StepResult exec_arm_ldst(uint32_t pc, uint32_t insn);
    StepResult exec_arm_ldm_stm(uint32_t pc, uint32_t insn);
    StepResult exec_arm_coproc(uint32_t insn);
};
