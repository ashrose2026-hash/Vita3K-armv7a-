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

#include <cpu/impl/interpreter_cpu.h>
#include <mem/functions.h>
#include <mem/ptr.h>
#include <util/log.h>

#include <bit>
#include <cmath>
#include <cstring>

namespace {

constexpr uint32_t CPSR_N = 1U << 31;
constexpr uint32_t CPSR_Z = 1U << 30;
constexpr uint32_t CPSR_C = 1U << 29;
constexpr uint32_t CPSR_V = 1U << 28;

constexpr uint32_t CPSR_IT_MASK = 0x0600FC00U;

constexpr uint32_t sign_extend(uint32_t value, unsigned bits) {
    const uint32_t shift = 32U - bits;
    return static_cast<uint32_t>((static_cast<int32_t>(value << shift)) >> shift);
}

constexpr uint32_t ror32(uint32_t val, uint32_t shift) {
    shift &= 31U;
    return shift ? ((val >> shift) | (val << (32U - shift))) : val;
}

constexpr uint32_t decode_itstate(uint32_t cpsr) {
    return ((cpsr >> 8) & 0xFCU) | ((cpsr >> 25) & 0x03U);
}

constexpr uint32_t encode_itstate(uint32_t cpsr, uint32_t it) {
    cpsr &= ~CPSR_IT_MASK;
    cpsr |= ((it & 0xFCU) << 8) | ((it & 0x03U) << 25);
    return cpsr;
}

constexpr uint32_t thumb_expand_imm_c(uint32_t imm12, bool carry_in, bool &carry_out) {
    carry_out = carry_in;
    if ((imm12 & 0xC00U) == 0) {
        const uint32_t imm8 = imm12 & 0xFFU;
        switch ((imm12 >> 8) & 0x3U) {
        case 0:
            return imm8;
        case 1:
            return (imm8 << 16) | imm8;
        case 2:
            return (imm8 << 24) | (imm8 << 8);
        case 3:
            return (imm8 << 24) | (imm8 << 16) | (imm8 << 8) | imm8;
        }
    }
    const uint32_t unrot = 0x80U | (imm12 & 0x7FU);
    const uint32_t rot = (imm12 >> 7) & 0x1FU;
    const uint32_t res = ror32(unrot, rot);
    carry_out = (res & (1U << 31)) != 0;
    return res;
}

constexpr uint32_t shift_c(uint32_t val, uint32_t type, uint32_t amount, bool carry_in, bool &carry_out) {
    carry_out = carry_in;
    if (amount == 0) {
        if (type == 3) {
            // RRX
            carry_out = (val & 1U) != 0;
            return (val >> 1) | (carry_in ? (1U << 31) : 0U);
        }
        return val;
    }
    switch (type) {
    case 0: // LSL
        if (amount < 32U) {
            carry_out = ((val >> (32U - amount)) & 1U) != 0;
            return val << amount;
        } else if (amount == 32U) {
            carry_out = (val & 1U) != 0;
            return 0;
        }
        carry_out = false;
        return 0;
    case 1: // LSR
        if (amount < 32U) {
            carry_out = ((val >> (amount - 1U)) & 1U) != 0;
            return val >> amount;
        } else if (amount == 32U) {
            carry_out = (val & (1U << 31)) != 0;
            return 0;
        }
        carry_out = false;
        return 0;
    case 2: // ASR
        if (amount < 32U) {
            carry_out = ((val >> (amount - 1U)) & 1U) != 0;
            return static_cast<uint32_t>(static_cast<int32_t>(val) >> amount);
        }
        carry_out = (val & (1U << 31)) != 0;
        return carry_out ? 0xFFFFFFFFU : 0U;
    case 3: // ROR
    default: {
        const uint32_t res = ror32(val, amount);
        carry_out = (res & (1U << 31)) != 0;
        return res;
    }
    }
}

} // namespace

InterpreterCPU::InterpreterCPU(MemState &mem, SceUID thread_id, std::size_t processor_id, bool cpu_opt)
    : CPUState(mem, thread_id, processor_id)
    , cpu_opt(cpu_opt) {
    (void)this->cpu_opt;
}

InterpreterCPU::~InterpreterCPU() = default;

bool InterpreterCPU::check_cond(uint32_t cond) const {
    const bool n = (cpsr & CPSR_N) != 0;
    const bool z = (cpsr & CPSR_Z) != 0;
    const bool c = (cpsr & CPSR_C) != 0;
    const bool v = (cpsr & CPSR_V) != 0;
    switch (cond & 0xFU) {
    case 0x0:
        return z; // EQ
    case 0x1:
        return !z; // NE
    case 0x2:
        return c; // CS/HS
    case 0x3:
        return !c; // CC/LO
    case 0x4:
        return n; // MI
    case 0x5:
        return !n; // PL
    case 0x6:
        return v; // VS
    case 0x7:
        return !v; // VC
    case 0x8:
        return c && !z; // HI
    case 0x9:
        return !c || z; // LS
    case 0xA:
        return n == v; // GE
    case 0xB:
        return n != v; // LT
    case 0xC:
        return !z && (n == v); // GT
    case 0xD:
        return z || (n != v); // LE
    case 0xE:
    case 0xF:
    default:
        return true; // AL
    }
}

bool InterpreterCPU::in_it_block() const {
    return (decode_itstate(cpsr) & 0x0FU) != 0;
}

uint32_t InterpreterCPU::current_it_cond() const {
    return (decode_itstate(cpsr) >> 4) & 0x0FU;
}

void InterpreterCPU::advance_it_state() {
    uint32_t it = decode_itstate(cpsr);
    if ((it & 0x07U) == 0) {
        it = 0;
    } else {
        it = (it & 0xE0U) | ((it << 1) & 0x1FU);
    }
    cpsr = encode_itstate(cpsr, it);
}

void InterpreterCPU::set_nz(uint32_t val) {
    cpsr &= ~(CPSR_N | CPSR_Z);
    if (val & (1U << 31))
        cpsr |= CPSR_N;
    if (val == 0)
        cpsr |= CPSR_Z;
}

void InterpreterCPU::set_nzc(uint32_t val, bool carry) {
    cpsr &= ~(CPSR_N | CPSR_Z | CPSR_C);
    if (val & (1U << 31))
        cpsr |= CPSR_N;
    if (val == 0)
        cpsr |= CPSR_Z;
    if (carry)
        cpsr |= CPSR_C;
}

void InterpreterCPU::set_nzcv_add(uint32_t a, uint32_t b, uint32_t carry_in, uint32_t res) {
    const uint64_t u_sum = static_cast<uint64_t>(a) + b + carry_in;
    const bool carry = u_sum > 0xFFFFFFFFULL;
    const bool overflow = ((~(a ^ b)) & (a ^ res) & (1U << 31)) != 0;
    cpsr &= ~(CPSR_N | CPSR_Z | CPSR_C | CPSR_V);
    if (res & (1U << 31))
        cpsr |= CPSR_N;
    if (res == 0)
        cpsr |= CPSR_Z;
    if (carry)
        cpsr |= CPSR_C;
    if (overflow)
        cpsr |= CPSR_V;
}

void InterpreterCPU::set_nzcv_sub(uint32_t a, uint32_t b, uint32_t carry_in, uint32_t res) {
    // In ARM, SUB is a + ~b + 1, SBC is a + ~b + C
    set_nzcv_add(a, ~b, carry_in, res);
}

uint32_t InterpreterCPU::read_reg_pc_aware(uint32_t idx, uint32_t pc_offset) const {
    if (idx == arm::REG_PC) {
        return regs[arm::REG_PC] + pc_offset;
    }
    return regs[idx & 0xFU];
}

void InterpreterCPU::set_branch_target(uint32_t val) {
    if (val & arm::THUMB_BIT) {
        cpsr |= arm::CPSR_T;
        regs[arm::REG_PC] = val & ~1U;
    } else {
        cpsr &= ~arm::CPSR_T;
        regs[arm::REG_PC] = val & ~3U;
    }
}

void InterpreterCPU::write_reg_interwork(uint32_t idx, uint32_t val) {
    if (idx == arm::REG_PC) {
        set_branch_target(val);
    } else {
        regs[idx & 0xFU] = val;
    }
}

bool InterpreterCPU::read_u8(uint32_t addr, uint8_t &out) const {
    if (!is_valid_addr(mem, addr))
        return false;
    out = *Ptr<const uint8_t>(addr).get(mem);
    return true;
}

bool InterpreterCPU::read_u16(uint32_t addr, uint16_t &out) const {
    if (!is_valid_addr(mem, addr) || !is_valid_addr(mem, addr + 1))
        return false;
    std::memcpy(&out, Ptr<const uint8_t>(addr).get(mem), sizeof(out));
    return true;
}

bool InterpreterCPU::read_u32(uint32_t addr, uint32_t &out) const {
    if (!is_valid_addr(mem, addr) || !is_valid_addr(mem, addr + 3))
        return false;
    std::memcpy(&out, Ptr<const uint8_t>(addr).get(mem), sizeof(out));
    return true;
}

bool InterpreterCPU::write_u8(uint32_t addr, uint8_t val) {
    if (!is_valid_addr(mem, addr))
        return false;
    *Ptr<uint8_t>(addr).get(mem) = val;
    return true;
}

bool InterpreterCPU::write_u16(uint32_t addr, uint16_t val) {
    if (!is_valid_addr(mem, addr) || !is_valid_addr(mem, addr + 1))
        return false;
    std::memcpy(Ptr<uint8_t>(addr).get(mem), &val, sizeof(val));
    return true;
}

bool InterpreterCPU::write_u32(uint32_t addr, uint32_t val) {
    if (!is_valid_addr(mem, addr) || !is_valid_addr(mem, addr + 3))
        return false;
    std::memcpy(Ptr<uint8_t>(addr).get(mem), &val, sizeof(val));
    return true;
}

GuestExit InterpreterCPU::run(RunMode mode) {
    const bool step = mode == RunMode::single_step;
    stop_requested.store(false, std::memory_order_relaxed);

    while (true) {
        if (stop_requested.exchange(false, std::memory_order_relaxed)) {
            return { GuestExit::Kind::stopped, 0, false };
        }

        const uint32_t pc = regs[arm::REG_PC];
        if (!step && return_pc != 0 && pc == (return_pc & ~1U)) {
            return { GuestExit::Kind::returned, regs[0], false };
        }

        if (log_code) {
            LOG_TRACE("INTERP pc=0x{:08X} thumb={} r0=0x{:08X} sp=0x{:08X} lr=0x{:08X}",
                pc, is_thumb_mode(), regs[0], regs[arm::REG_SP], regs[arm::REG_LR]);
        }

        const StepResult res = is_thumb_mode() ? step_thumb(pc) : step_arm(pc);

        if (res == StepResult::Fault) {
            return { GuestExit::Kind::fault };
        }
        if (res == StepResult::Import) {
            uint32_t nid = 0;
            read_u32(pc + arm::ARM_INSTRUCTION_SIZE, nid);
            return { GuestExit::Kind::import, nid, step };
        }
        if (res == StepResult::Breakpoint) {
            return { GuestExit::Kind::stopped, 0, true };
        }
        if (res == StepResult::Undefined) {
            LOG_WARN("InterpreterCPU: unhandled instruction at PC=0x{:08X} (thumb={})", pc, is_thumb_mode());
            return { GuestExit::Kind::fault };
        }
        if (step) {
            return { GuestExit::Kind::stopped, 0, true };
        }
    }
}

InterpreterCPU::StepResult InterpreterCPU::step_arm(uint32_t pc) {
    uint32_t insn = 0;
    if (!read_u32(pc, insn)) {
        return StepResult::Fault;
    }

    const uint32_t cond = (insn >> 28) & 0xFU;

    // Unconditional instructions (cond == 0xF)
    if (cond == 0xFU) {
        // BLX immediate
        if ((insn & 0x0E000000U) == 0x0A000000U) {
            const uint32_t h = (insn >> 24) & 1U;
            const uint32_t imm24 = sign_extend(insn & 0x00FFFFFFU, 24) << 2;
            const uint32_t target = (pc + 8U) + imm24 + (h << 1);
            regs[arm::REG_LR] = pc + 4U;
            set_branch_target(target | 1U);
            return StepResult::Continue;
        }
        // DMB / DSB / ISB / PLD / etc. -> treat as NOP
        if ((insn & 0x0FF00000U) == 0x05700000U || (insn & 0x0D700000U) == 0x05500000U) {
            regs[arm::REG_PC] = pc + 4U;
            return StepResult::Continue;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Undefined;
    }

    if (!check_cond(cond)) {
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // SVC (Vita3K import call)
    if ((insn & 0x0F000000U) == 0x0F000000U) {
        return StepResult::Import;
    }

    // BKPT
    if ((insn & 0x0FF000F0U) == 0x01200070U) {
        return StepResult::Breakpoint;
    }

    // BX / BLX register
    if ((insn & 0x0FFFFFF0U) == 0x012FFF10U) {
        const uint32_t target = read_reg_pc_aware(insn & 0xFU, 8U);
        set_branch_target(target);
        return StepResult::Continue;
    }
    if ((insn & 0x0FFFFFF0U) == 0x012FFF30U) {
        const uint32_t target = read_reg_pc_aware(insn & 0xFU, 8U);
        regs[arm::REG_LR] = pc + 4U;
        set_branch_target(target);
        return StepResult::Continue;
    }

    // CLZ
    if ((insn & 0x0FFF0FF0U) == 0x016F0F10U) {
        const uint32_t rd = (insn >> 12) & 0xFU;
        const uint32_t rm = insn & 0xFU;
        regs[rd] = static_cast<uint32_t>(std::countl_zero(regs[rm]));
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // MOVW / MOVT
    if ((insn & 0x0FB00000U) == 0x03000000U) {
        const uint32_t rd = (insn >> 12) & 0xFU;
        const uint32_t imm16 = ((insn >> 4) & 0xF000U) | (insn & 0xFFFU);
        if ((insn & 0x00400000U) != 0) {
            regs[rd] = (regs[rd] & 0x0000FFFFU) | (imm16 << 16);
        } else {
            regs[rd] = imm16;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // B / BL
    if ((insn & 0x0E000000U) == 0x0A000000U) {
        const bool link = (insn & (1U << 24)) != 0;
        const uint32_t off = sign_extend(insn & 0x00FFFFFFU, 24) << 2;
        if (link) {
            regs[arm::REG_LR] = pc + 4U;
        }
        regs[arm::REG_PC] = (pc + 8U) + off;
        return StepResult::Continue;
    }

    // MRS / MSR
    if ((insn & 0x0FBF0FFFU) == 0x010F0000U) {
        const uint32_t rd = (insn >> 12) & 0xFU;
        regs[rd] = cpsr;
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }
    if ((insn & 0x0DB0F000U) == 0x0120F000U || (insn & 0x0FB0F000U) == 0x0320F000U) {
        uint32_t val = 0;
        if (insn & (1U << 25)) {
            val = ror32(insn & 0xFFU, ((insn >> 8) & 0xFU) * 2U);
        } else {
            val = regs[insn & 0xFU];
        }
        if (insn & (1U << 19)) {
            cpsr = (cpsr & ~0xF8000000U) | (val & 0xF8000000U);
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // Exclusive load/store (LDREX/STREX/CLREX)
    if ((insn & 0x0F900FF0U) == 0x01900F90U) {
        const uint32_t rn = (insn >> 16) & 0xFU;
        const uint32_t rt = (insn >> 12) & 0xFU;
        const uint32_t op = (insn >> 21) & 0x3U;
        const uint32_t addr = regs[rn];
        uint32_t val = 0;
        if (op == 0) {
            if (!read_u32(addr, val))
                return StepResult::Fault;
        } else if (op == 2) {
            uint8_t b = 0;
            if (!read_u8(addr, b))
                return StepResult::Fault;
            val = b;
        } else if (op == 3) {
            uint16_t h = 0;
            if (!read_u16(addr, h))
                return StepResult::Fault;
            val = h;
        }
        exclusive_valid = true;
        exclusive_addr = addr;
        exclusive_val = val;
        regs[rt] = val;
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }
    if ((insn & 0x0F900FF0U) == 0x01800F90U) {
        const uint32_t rn = (insn >> 16) & 0xFU;
        const uint32_t rd = (insn >> 12) & 0xFU;
        const uint32_t rt = insn & 0xFU;
        const uint32_t op = (insn >> 21) & 0x3U;
        const uint32_t addr = regs[rn];
        if (exclusive_valid && exclusive_addr == addr) {
            bool ok = true;
            if (op == 0)
                ok = write_u32(addr, regs[rt]);
            else if (op == 2)
                ok = write_u8(addr, static_cast<uint8_t>(regs[rt]));
            else if (op == 3)
                ok = write_u16(addr, static_cast<uint16_t>(regs[rt]));
            if (!ok)
                return StepResult::Fault;
            regs[rd] = 0;
            exclusive_valid = false;
        } else {
            regs[rd] = 1;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // Multiply / Multiply long
    if ((insn & 0x0FC000F0U) == 0x00000090U) {
        const bool acc = (insn & (1U << 21)) != 0;
        const bool set_flags = (insn & (1U << 20)) != 0;
        const uint32_t rd = (insn >> 16) & 0xFU;
        const uint32_t ra = (insn >> 12) & 0xFU;
        const uint32_t rm = (insn >> 8) & 0xFU;
        const uint32_t rn = insn & 0xFU;
        uint32_t res = regs[rn] * regs[rm];
        if (acc)
            res += regs[ra];
        regs[rd] = res;
        if (set_flags)
            set_nz(res);
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }
    if ((insn & 0x0F8000F0U) == 0x00800090U) {
        const bool is_signed = (insn & (1U << 22)) != 0;
        const bool acc = (insn & (1U << 21)) != 0;
        const bool set_flags = (insn & (1U << 20)) != 0;
        const uint32_t rd_hi = (insn >> 16) & 0xFU;
        const uint32_t rd_lo = (insn >> 12) & 0xFU;
        const uint32_t rm = (insn >> 8) & 0xFU;
        const uint32_t rn = insn & 0xFU;
        uint64_t res = is_signed
            ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(regs[rn])) * static_cast<int64_t>(static_cast<int32_t>(regs[rm])))
            : static_cast<uint64_t>(regs[rn]) * static_cast<uint64_t>(regs[rm]);
        if (acc) {
            res += (static_cast<uint64_t>(regs[rd_hi]) << 32) | regs[rd_lo];
        }
        regs[rd_lo] = static_cast<uint32_t>(res);
        regs[rd_hi] = static_cast<uint32_t>(res >> 32);
        if (set_flags) {
            cpsr &= ~(CPSR_N | CPSR_Z);
            if (res & (1ULL << 63))
                cpsr |= CPSR_N;
            if (res == 0)
                cpsr |= CPSR_Z;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // SDIV / UDIV
    if ((insn & 0x0FD0F0F0U) == 0x0710F010U) {
        const bool is_signed = (insn & (1U << 21)) == 0;
        const uint32_t rd = (insn >> 16) & 0xFU;
        const uint32_t rm = (insn >> 8) & 0xFU;
        const uint32_t rn = insn & 0xFU;
        if (regs[rm] == 0) {
            regs[rd] = 0;
        } else if (is_signed) {
            const int32_t a = static_cast<int32_t>(regs[rn]);
            const int32_t b = static_cast<int32_t>(regs[rm]);
            regs[rd] = (a == INT32_MIN && b == -1) ? static_cast<uint32_t>(INT32_MIN) : static_cast<uint32_t>(a / b);
        } else {
            regs[rd] = regs[rn] / regs[rm];
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // Halfword / signed byte / dual load/store
    if ((insn & 0x0E000090U) == 0x00000090U && ((insn & 0x00000060U) != 0)) {
        const bool p = (insn & (1U << 24)) != 0;
        const bool u = (insn & (1U << 23)) != 0;
        const bool i = (insn & (1U << 22)) != 0;
        const bool w = (insn & (1U << 21)) != 0;
        const bool l = (insn & (1U << 20)) != 0;
        const uint32_t rn = (insn >> 16) & 0xFU;
        const uint32_t rt = (insn >> 12) & 0xFU;
        const uint32_t sh = (insn >> 5) & 0x3U;
        const uint32_t off = i ? (((insn >> 4) & 0xF0U) | (insn & 0xFU)) : regs[insn & 0xFU];
        const uint32_t base = read_reg_pc_aware(rn, 8U);
        const uint32_t offset_addr = u ? (base + off) : (base - off);
        const uint32_t addr = p ? offset_addr : base;
        if (l) {
            if (sh == 1) {
                uint16_t h = 0;
                if (!read_u16(addr, h))
                    return StepResult::Fault;
                regs[rt] = h;
            } else if (sh == 2) {
                uint8_t b = 0;
                if (!read_u8(addr, b))
                    return StepResult::Fault;
                regs[rt] = sign_extend(b, 8);
            } else if (sh == 3) {
                uint16_t h = 0;
                if (!read_u16(addr, h))
                    return StepResult::Fault;
                regs[rt] = sign_extend(h, 16);
            }
        } else {
            if (sh == 1) {
                if (!write_u16(addr, static_cast<uint16_t>(regs[rt])))
                    return StepResult::Fault;
            } else if (sh == 2) {
                // LDRD
                uint32_t v0 = 0, v1 = 0;
                if (!read_u32(addr, v0) || !read_u32(addr + 4, v1))
                    return StepResult::Fault;
                regs[rt] = v0;
                regs[(rt + 1) & 0xFU] = v1;
            } else if (sh == 3) {
                // STRD
                if (!write_u32(addr, regs[rt]) || !write_u32(addr + 4, regs[(rt + 1) & 0xFU]))
                    return StepResult::Fault;
            }
        }
        if (!p || w) {
            regs[rn] = offset_addr;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // Coprocessor (CP15 TPIDR + basic VFP)
    if ((insn & 0x0E000000U) == 0x0C000000U) {
        regs[arm::REG_PC] = pc + 4U;
        return exec_arm_coproc(insn);
    }

    // LDM / STM
    if ((insn & 0x0E000000U) == 0x08000000U) {
        return exec_arm_ldm_stm(pc, insn);
    }

    // LDR / STR / LDRB / STRB
    if ((insn & 0x0C000000U) == 0x04000000U) {
        return exec_arm_ldst(pc, insn);
    }

    // Data processing
    if ((insn & 0x0C000000U) == 0x00000000U) {
        return exec_arm_dp(pc, insn);
    }

    return StepResult::Undefined;
}

InterpreterCPU::StepResult InterpreterCPU::exec_arm_dp(uint32_t pc, uint32_t insn) {
    const uint32_t opcode = (insn >> 21) & 0xFU;
    const bool set_flags = (insn & (1U << 20)) != 0;
    const uint32_t rn = (insn >> 16) & 0xFU;
    const uint32_t rd = (insn >> 12) & 0xFU;
    const bool old_c = (cpsr & CPSR_C) != 0;
    bool carry = old_c;
    uint32_t rhs = 0;

    if (insn & (1U << 25)) {
        const uint32_t imm8 = insn & 0xFFU;
        const uint32_t rot = ((insn >> 8) & 0xFU) * 2U;
        rhs = ror32(imm8, rot);
        if (rot != 0)
            carry = (rhs & (1U << 31)) != 0;
    } else {
        const uint32_t rm = insn & 0xFU;
        const uint32_t shift_type = (insn >> 5) & 0x3U;
        uint32_t shift_amt = 0;
        if (insn & (1U << 4)) {
            shift_amt = regs[(insn >> 8) & 0xFU] & 0xFFU;
        } else {
            shift_amt = (insn >> 7) & 0x1FU;
            if (shift_amt == 0 && (shift_type == 1 || shift_type == 2))
                shift_amt = 32U;
        }
        rhs = shift_c(read_reg_pc_aware(rm, 8U), shift_type, shift_amt, old_c, carry);
    }

    const uint32_t lhs = read_reg_pc_aware(rn, 8U);
    uint32_t res = 0;
    bool write_rd = true;
    bool wrote_pc = false;

    switch (opcode) {
    case 0x0:
        res = lhs & rhs;
        if (set_flags)
            set_nzc(res, carry);
        break; // AND
    case 0x1:
        res = lhs ^ rhs;
        if (set_flags)
            set_nzc(res, carry);
        break; // EOR
    case 0x2:
        res = lhs - rhs;
        if (set_flags)
            set_nzcv_sub(lhs, rhs, 1, res);
        break; // SUB
    case 0x3:
        res = rhs - lhs;
        if (set_flags)
            set_nzcv_sub(rhs, lhs, 1, res);
        break; // RSB
    case 0x4:
        res = lhs + rhs;
        if (set_flags)
            set_nzcv_add(lhs, rhs, 0, res);
        break; // ADD
    case 0x5:
        res = lhs + rhs + (old_c ? 1U : 0U);
        if (set_flags)
            set_nzcv_add(lhs, rhs, old_c ? 1U : 0U, res);
        break; // ADC
    case 0x6:
        res = lhs - rhs - (old_c ? 0U : 1U);
        if (set_flags)
            set_nzcv_sub(lhs, rhs, old_c ? 1U : 0U, res);
        break; // SBC
    case 0x7:
        res = rhs - lhs - (old_c ? 0U : 1U);
        if (set_flags)
            set_nzcv_sub(rhs, lhs, old_c ? 1U : 0U, res);
        break; // RSC
    case 0x8:
        res = lhs & rhs;
        set_nzc(res, carry);
        write_rd = false;
        break; // TST
    case 0x9:
        res = lhs ^ rhs;
        set_nzc(res, carry);
        write_rd = false;
        break; // TEQ
    case 0xA:
        res = lhs - rhs;
        set_nzcv_sub(lhs, rhs, 1, res);
        write_rd = false;
        break; // CMP
    case 0xB:
        res = lhs + rhs;
        set_nzcv_add(lhs, rhs, 0, res);
        write_rd = false;
        break; // CMN
    case 0xC:
        res = lhs | rhs;
        if (set_flags)
            set_nzc(res, carry);
        break; // ORR
    case 0xD:
        res = rhs;
        if (set_flags)
            set_nzc(res, carry);
        break; // MOV
    case 0xE:
        res = lhs & ~rhs;
        if (set_flags)
            set_nzc(res, carry);
        break; // BIC
    case 0xF:
        res = ~rhs;
        if (set_flags)
            set_nzc(res, carry);
        break; // MVN
    }

    if (write_rd) {
        if (rd == arm::REG_PC) {
            regs[arm::REG_PC] = res & ~3U;
            wrote_pc = true;
        } else {
            regs[rd] = res;
        }
    }
    if (!wrote_pc) {
        regs[arm::REG_PC] = pc + 4U;
    }
    return StepResult::Continue;
}

InterpreterCPU::StepResult InterpreterCPU::exec_arm_ldst(uint32_t pc, uint32_t insn) {
    const bool i = (insn & (1U << 25)) != 0;
    const bool p = (insn & (1U << 24)) != 0;
    const bool u = (insn & (1U << 23)) != 0;
    const bool b = (insn & (1U << 22)) != 0;
    const bool w = (insn & (1U << 21)) != 0;
    const bool l = (insn & (1U << 20)) != 0;
    const uint32_t rn = (insn >> 16) & 0xFU;
    const uint32_t rt = (insn >> 12) & 0xFU;

    uint32_t off = 0;
    if (!i) {
        off = insn & 0xFFFU;
    } else {
        const uint32_t rm = insn & 0xFU;
        const uint32_t st = (insn >> 5) & 0x3U;
        uint32_t sa = (insn >> 7) & 0x1FU;
        if (sa == 0 && (st == 1 || st == 2))
            sa = 32U;
        bool dummy = false;
        off = shift_c(regs[rm], st, sa, (cpsr & CPSR_C) != 0, dummy);
    }

    const uint32_t base = read_reg_pc_aware(rn, 8U);
    const uint32_t offset_addr = u ? (base + off) : (base - off);
    const uint32_t addr = p ? offset_addr : base;
    bool wrote_pc = false;

    if (l) {
        if (b) {
            uint8_t val = 0;
            if (!read_u8(addr, val))
                return StepResult::Fault;
            regs[rt] = val;
        } else {
            uint32_t val = 0;
            if (!read_u32(addr, val))
                return StepResult::Fault;
            if (rt == arm::REG_PC) {
                set_branch_target(val);
                wrote_pc = true;
            } else {
                regs[rt] = val;
            }
        }
    } else {
        const uint32_t val = read_reg_pc_aware(rt, 12U);
        if (b) {
            if (!write_u8(addr, static_cast<uint8_t>(val)))
                return StepResult::Fault;
        } else {
            if (!write_u32(addr, val))
                return StepResult::Fault;
        }
    }

    if ((!p || w) && !(l && rt == rn)) {
        regs[rn] = offset_addr;
    }
    if (!wrote_pc) {
        regs[arm::REG_PC] = pc + 4U;
    }
    return StepResult::Continue;
}

InterpreterCPU::StepResult InterpreterCPU::exec_arm_ldm_stm(uint32_t pc, uint32_t insn) {
    const bool p = (insn & (1U << 24)) != 0;
    const bool u = (insn & (1U << 23)) != 0;
    const bool w = (insn & (1U << 21)) != 0;
    const bool l = (insn & (1U << 20)) != 0;
    const uint32_t rn = (insn >> 16) & 0xFU;
    const uint32_t reg_list = insn & 0xFFFFU;
    const uint32_t count = static_cast<uint32_t>(std::popcount(reg_list));
    uint32_t addr = regs[rn];
    const uint32_t new_rn = u ? (addr + count * 4U) : (addr - count * 4U);

    if (!u) {
        addr = p ? (addr - count * 4U) : (addr - count * 4U + 4U);
    } else if (p) {
        addr += 4U;
    }

    bool wrote_pc = false;
    for (uint32_t r = 0; r < 16; ++r) {
        if ((reg_list & (1U << r)) == 0)
            continue;
        if (l) {
            uint32_t val = 0;
            if (!read_u32(addr, val))
                return StepResult::Fault;
            if (r == arm::REG_PC) {
                set_branch_target(val);
                wrote_pc = true;
            } else {
                regs[r] = val;
            }
        } else {
            if (!write_u32(addr, read_reg_pc_aware(r, 8U)))
                return StepResult::Fault;
        }
        addr += 4U;
    }

    if (w && !(l && (reg_list & (1U << rn)))) {
        regs[rn] = new_rn;
    }
    if (!wrote_pc) {
        regs[arm::REG_PC] = pc + 4U;
    }
    return StepResult::Continue;
}

InterpreterCPU::StepResult InterpreterCPU::exec_arm_coproc(uint32_t insn) {
    const uint32_t coproc = (insn >> 8) & 0xFU;
    if (coproc == arm::CP15) {
        const bool is_mrc = (insn & (1U << 20)) != 0;
        const uint32_t opc1 = (insn >> 21) & 0x7U;
        const uint32_t crn = (insn >> 16) & 0xFU;
        const uint32_t rt = (insn >> 12) & 0xFU;
        const uint32_t crm = insn & 0xFU;
        const uint32_t opc2 = (insn >> 5) & 0x7U;
        if (opc1 == 0 && crn == 13 && crm == 0) {
            if (opc2 == 3 && is_mrc) {
                regs[rt] = tpidruro;
                return StepResult::Continue;
            }
            if (opc2 == 2) {
                if (is_mrc)
                    regs[rt] = tpidrurw;
                else
                    tpidrurw = regs[rt];
                return StepResult::Continue;
            }
        }
        return StepResult::Continue;
    }
    return StepResult::Continue;
}

InterpreterCPU::StepResult InterpreterCPU::step_thumb(uint32_t pc) {
    uint16_t hw1 = 0;
    if (!read_u16(pc, hw1)) {
        return StepResult::Fault;
    }
    const uint32_t top5 = hw1 >> 11;
    const bool is_32bit = (top5 == 0x1D || top5 == 0x1E || top5 == 0x1F);
    if (is_32bit) {
        uint16_t hw2 = 0;
        if (!read_u16(pc + 2U, hw2)) {
            return StepResult::Fault;
        }
        if (in_it_block()) {
            const bool exec = check_cond(current_it_cond());
            advance_it_state();
            if (!exec) {
                regs[arm::REG_PC] = pc + 4U;
                return StepResult::Continue;
            }
        }
        return step_thumb32(pc, hw1, hw2);
    }

    // IT instruction itself is not conditional on the current IT block
    if ((hw1 & 0xFF00U) == 0xBF00U && (hw1 & 0x000FU) != 0) {
        cpsr = encode_itstate(cpsr, hw1 & 0xFFU);
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }

    if (in_it_block()) {
        const bool exec = check_cond(current_it_cond());
        advance_it_state();
        if (!exec) {
            regs[arm::REG_PC] = pc + 2U;
            return StepResult::Continue;
        }
    }
    return step_thumb16(pc, hw1);
}

InterpreterCPU::StepResult InterpreterCPU::step_thumb16(uint32_t pc, uint16_t insn) {
    // NOP / hints
    if ((insn & 0xFF00U) == 0xBF00U) {
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // SVC
    if ((insn & 0xFF00U) == 0xDF00U) {
        return StepResult::Import;
    }
    // BKPT
    if ((insn & 0xFF00U) == 0xBE00U) {
        return StepResult::Breakpoint;
    }
    // Shift by immediate / add/sub / mov/cmp/add/sub imm8
    if ((insn & 0xE000U) == 0x0000U) {
        const uint32_t op = (insn >> 11) & 0x3U;
        const uint32_t rd = insn & 0x7U;
        const uint32_t rm = (insn >> 3) & 0x7U;
        if (op < 3) {
            uint32_t imm5 = (insn >> 6) & 0x1FU;
            if (imm5 == 0 && op != 0)
                imm5 = 32U;
            bool carry = (cpsr & CPSR_C) != 0;
            regs[rd] = shift_c(regs[rm], op, imm5, carry, carry);
            if (!in_it_block())
                set_nzc(regs[rd], carry);
        } else {
            const uint32_t rn = (insn >> 6) & 0x7U;
            const bool is_imm = (insn & (1U << 10)) != 0;
            const bool is_sub = (insn & (1U << 9)) != 0;
            const uint32_t lhs = regs[rm];
            const uint32_t rhs = is_imm ? rn : regs[rn];
            const uint32_t res = is_sub ? (lhs - rhs) : (lhs + rhs);
            regs[rd] = res;
            if (!in_it_block()) {
                if (is_sub)
                    set_nzcv_sub(lhs, rhs, 1, res);
                else
                    set_nzcv_add(lhs, rhs, 0, res);
            }
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    if ((insn & 0xE000U) == 0x2000U) {
        const uint32_t op = (insn >> 11) & 0x3U;
        const uint32_t rd = (insn >> 8) & 0x7U;
        const uint32_t imm8 = insn & 0xFFU;
        if (op == 0) {
            regs[rd] = imm8;
            if (!in_it_block())
                set_nz(imm8);
        } else if (op == 1) {
            set_nzcv_sub(regs[rd], imm8, 1, regs[rd] - imm8);
        } else if (op == 2) {
            const uint32_t res = regs[rd] + imm8;
            if (!in_it_block())
                set_nzcv_add(regs[rd], imm8, 0, res);
            regs[rd] = res;
        } else {
            const uint32_t res = regs[rd] - imm8;
            if (!in_it_block())
                set_nzcv_sub(regs[rd], imm8, 1, res);
            regs[rd] = res;
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // Special data / BX / BLX
    if ((insn & 0xFC00U) == 0x4400U) {
        const uint32_t op = (insn >> 8) & 0x3U;
        const uint32_t rm = (insn >> 3) & 0xFU;
        const uint32_t rdn = ((insn >> 4) & 0x8U) | (insn & 0x7U);
        if (op == 3) {
            const uint32_t target = read_reg_pc_aware(rm, 4U);
            if (insn & (1U << 7)) {
                regs[arm::REG_LR] = (pc + 2U) | 1U;
            }
            set_branch_target(target);
            return StepResult::Continue;
        }
        const uint32_t lhs = read_reg_pc_aware(rdn, 4U);
        const uint32_t rhs = read_reg_pc_aware(rm, 4U);
        if (op == 0) {
            write_reg_interwork(rdn, lhs + rhs);
            if (rdn == arm::REG_PC)
                return StepResult::Continue;
        } else if (op == 1) {
            set_nzcv_sub(lhs, rhs, 1, lhs - rhs);
        } else if (op == 2) {
            write_reg_interwork(rdn, rhs);
            if (rdn == arm::REG_PC)
                return StepResult::Continue;
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // Data processing register (0x4000-0x43FF)
    if ((insn & 0xFC00U) == 0x4000U) {
        const uint32_t op = (insn >> 6) & 0xFU;
        const uint32_t rm = (insn >> 3) & 0x7U;
        const uint32_t rd = insn & 0x7U;
        const uint32_t lhs = regs[rd];
        const uint32_t rhs = regs[rm];
        bool carry = (cpsr & CPSR_C) != 0;
        switch (op) {
        case 0x0:
            regs[rd] = lhs & rhs;
            if (!in_it_block())
                set_nz(regs[rd]);
            break;
        case 0x1:
            regs[rd] = lhs ^ rhs;
            if (!in_it_block())
                set_nz(regs[rd]);
            break;
        case 0x2:
            regs[rd] = shift_c(lhs, 0, rhs & 0xFFU, carry, carry);
            if (!in_it_block())
                set_nzc(regs[rd], carry);
            break;
        case 0x3:
            regs[rd] = shift_c(lhs, 1, rhs & 0xFFU, carry, carry);
            if (!in_it_block())
                set_nzc(regs[rd], carry);
            break;
        case 0x4:
            regs[rd] = shift_c(lhs, 2, rhs & 0xFFU, carry, carry);
            if (!in_it_block())
                set_nzc(regs[rd], carry);
            break;
        case 0x5:
            regs[rd] = lhs + rhs + (carry ? 1U : 0U);
            if (!in_it_block())
                set_nzcv_add(lhs, rhs, carry ? 1U : 0U, regs[rd]);
            break;
        case 0x6:
            regs[rd] = lhs - rhs - (carry ? 0U : 1U);
            if (!in_it_block())
                set_nzcv_sub(lhs, rhs, carry ? 1U : 0U, regs[rd]);
            break;
        case 0x7:
            regs[rd] = shift_c(lhs, 3, rhs & 0xFFU, carry, carry);
            if (!in_it_block())
                set_nzc(regs[rd], carry);
            break;
        case 0x8:
            set_nz(lhs & rhs);
            break;
        case 0x9:
            regs[rd] = 0U - rhs;
            if (!in_it_block())
                set_nzcv_sub(0, rhs, 1, regs[rd]);
            break;
        case 0xA:
            set_nzcv_sub(lhs, rhs, 1, lhs - rhs);
            break;
        case 0xB:
            set_nzcv_add(lhs, rhs, 0, lhs + rhs);
            break;
        case 0xC:
            regs[rd] = lhs | rhs;
            if (!in_it_block())
                set_nz(regs[rd]);
            break;
        case 0xD:
            regs[rd] = lhs * rhs;
            if (!in_it_block())
                set_nz(regs[rd]);
            break;
        case 0xE:
            regs[rd] = lhs & ~rhs;
            if (!in_it_block())
                set_nz(regs[rd]);
            break;
        case 0xF:
            regs[rd] = ~rhs;
            if (!in_it_block())
                set_nz(regs[rd]);
            break;
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // PC-relative LDR
    if ((insn & 0xF800U) == 0x4800U) {
        const uint32_t rt = (insn >> 8) & 0x7U;
        const uint32_t addr = ((pc + 4U) & ~3U) + ((insn & 0xFFU) << 2);
        uint32_t val = 0;
        if (!read_u32(addr, val))
            return StepResult::Fault;
        regs[rt] = val;
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // SP-relative LDR / STR
    if ((insn & 0xF000U) == 0x9000U) {
        const bool is_load = (insn & (1U << 11)) != 0;
        const uint32_t rt = (insn >> 8) & 0x7U;
        const uint32_t addr = regs[arm::REG_SP] + ((insn & 0xFFU) << 2);
        if (is_load) {
            uint32_t val = 0;
            if (!read_u32(addr, val))
                return StepResult::Fault;
            regs[rt] = val;
        } else {
            if (!write_u32(addr, regs[rt]))
                return StepResult::Fault;
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // Immediate LDR/STR/LDRB/STRB/LDRH/STRH
    if ((insn & 0xE000U) == 0x6000U) {
        const bool b = (insn & (1U << 12)) != 0;
        const bool l = (insn & (1U << 11)) != 0;
        const uint32_t imm5 = (insn >> 6) & 0x1FU;
        const uint32_t rn = (insn >> 3) & 0x7U;
        const uint32_t rt = insn & 0x7U;
        const uint32_t addr = regs[rn] + (b ? imm5 : (imm5 << 2));
        if (l) {
            if (b) {
                uint8_t v = 0;
                if (!read_u8(addr, v))
                    return StepResult::Fault;
                regs[rt] = v;
            } else {
                uint32_t v = 0;
                if (!read_u32(addr, v))
                    return StepResult::Fault;
                regs[rt] = v;
            }
        } else {
            if (b) {
                if (!write_u8(addr, static_cast<uint8_t>(regs[rt])))
                    return StepResult::Fault;
            } else {
                if (!write_u32(addr, regs[rt]))
                    return StepResult::Fault;
            }
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // PUSH / POP
    if ((insn & 0xFE00U) == 0xB400U) {
        const uint32_t list = (insn & 0xFFU) | ((insn & (1U << 8)) ? (1U << arm::REG_LR) : 0U);
        const uint32_t count = static_cast<uint32_t>(std::popcount(list));
        uint32_t addr = regs[arm::REG_SP] - count * 4U;
        regs[arm::REG_SP] = addr;
        for (uint32_t r = 0; r < 16; ++r) {
            if ((list & (1U << r)) == 0)
                continue;
            if (!write_u32(addr, regs[r]))
                return StepResult::Fault;
            addr += 4U;
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    if ((insn & 0xFE00U) == 0xBC00U) {
        const uint32_t list = (insn & 0xFFU) | ((insn & (1U << 8)) ? (1U << arm::REG_PC) : 0U);
        uint32_t addr = regs[arm::REG_SP];
        bool wrote_pc = false;
        for (uint32_t r = 0; r < 16; ++r) {
            if ((list & (1U << r)) == 0)
                continue;
            uint32_t val = 0;
            if (!read_u32(addr, val))
                return StepResult::Fault;
            if (r == arm::REG_PC) {
                set_branch_target(val);
                wrote_pc = true;
            } else {
                regs[r] = val;
            }
            addr += 4U;
        }
        regs[arm::REG_SP] = addr;
        if (!wrote_pc)
            regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // ADD SP, #imm / SUB SP, #imm
    if ((insn & 0xFF00U) == 0xB000U) {
        const uint32_t imm = (insn & 0x7FU) << 2;
        if (insn & (1U << 7))
            regs[arm::REG_SP] -= imm;
        else
            regs[arm::REG_SP] += imm;
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }
    // Conditional branch
    if ((insn & 0xF000U) == 0xD000U) {
        const uint32_t cond = (insn >> 8) & 0xFU;
        if (cond == 0xE) {
            return StepResult::Undefined;
        }
        if (check_cond(cond)) {
            regs[arm::REG_PC] = (pc + 4U) + (sign_extend(insn & 0xFFU, 8) << 1);
        } else {
            regs[arm::REG_PC] = pc + 2U;
        }
        return StepResult::Continue;
    }
    // Unconditional branch
    if ((insn & 0xF800U) == 0xE000U) {
        regs[arm::REG_PC] = (pc + 4U) + (sign_extend(insn & 0x7FFU, 11) << 1);
        return StepResult::Continue;
    }
    // CBZ / CBNZ
    if ((insn & 0xF500U) == 0xB100U) {
        const bool nz = (insn & (1U << 11)) != 0;
        const uint32_t i = (insn >> 9) & 1U;
        const uint32_t imm5 = (insn >> 3) & 0x1FU;
        const uint32_t rn = insn & 0x7U;
        const bool take = nz ? (regs[rn] != 0) : (regs[rn] == 0);
        if (take) {
            regs[arm::REG_PC] = (pc + 4U) + (((i << 5) | imm5) << 1);
        } else {
            regs[arm::REG_PC] = pc + 2U;
        }
        return StepResult::Continue;
    }
    // SXTH / SXTB / UXTH / UXTB
    if ((insn & 0xFF00U) == 0xB200U) {
        const uint32_t op = (insn >> 6) & 0x3U;
        const uint32_t rm = (insn >> 3) & 0x7U;
        const uint32_t rd = insn & 0x7U;
        switch (op) {
        case 0:
            regs[rd] = sign_extend(regs[rm] & 0xFFFFU, 16);
            break;
        case 1:
            regs[rd] = sign_extend(regs[rm] & 0xFFU, 8);
            break;
        case 2:
            regs[rd] = regs[rm] & 0xFFFFU;
            break;
        case 3:
            regs[rd] = regs[rm] & 0xFFU;
            break;
        }
        regs[arm::REG_PC] = pc + 2U;
        return StepResult::Continue;
    }

    return StepResult::Undefined;
}

InterpreterCPU::StepResult InterpreterCPU::step_thumb32(uint32_t pc, uint16_t hw1, uint16_t hw2) {
    const uint32_t insn = (static_cast<uint32_t>(hw1) << 16) | hw2;

    // BL / BLX / B.W
    if ((hw1 & 0xF800U) == 0xF000U && (hw2 & 0x8000U) != 0) {
        const uint32_t s = (hw1 >> 10) & 1U;
        const uint32_t j1 = (hw2 >> 13) & 1U;
        const uint32_t j2 = (hw2 >> 11) & 1U;
        const uint32_t i1 = ~(j1 ^ s) & 1U;
        const uint32_t i2 = ~(j2 ^ s) & 1U;
        if ((hw2 & 0x1000U) != 0) {
            // BL / BLX / B.W unconditional
            const uint32_t imm25 = (s << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FFU) << 12) | ((hw2 & 0x7FFU) << 1);
            const uint32_t target = (pc + 4U) + sign_extend(imm25, 25);
            if ((hw2 & 0x4000U) != 0) {
                regs[arm::REG_LR] = (pc + 4U) | 1U;
                if ((hw2 & 0x1000U) != 0) {
                    set_branch_target(target | 1U);
                } else {
                    set_branch_target(target & ~3U);
                }
            } else {
                regs[arm::REG_PC] = target;
            }
            return StepResult::Continue;
        }
        // Conditional B.W
        const uint32_t cond = (hw1 >> 6) & 0xFU;
        if (check_cond(cond)) {
            const uint32_t imm21 = (s << 20) | (j2 << 19) | (j1 << 18) | ((hw1 & 0x3FU) << 12) | ((hw2 & 0x7FFU) << 1);
            regs[arm::REG_PC] = (pc + 4U) + sign_extend(imm21, 21);
        } else {
            regs[arm::REG_PC] = pc + 4U;
        }
        return StepResult::Continue;
    }

    // MOVW / MOVT
    if ((hw1 & 0xFBF0U) == 0xF240U || (hw1 & 0xFBF0U) == 0xF2C0U) {
        const bool is_movt = (hw1 & 0x0080U) != 0;
        const uint32_t i = (hw1 >> 10) & 1U;
        const uint32_t imm4 = hw1 & 0xFU;
        const uint32_t imm3 = (hw2 >> 12) & 0x7U;
        const uint32_t rd = (hw2 >> 8) & 0xFU;
        const uint32_t imm8 = hw2 & 0xFFU;
        const uint32_t imm16 = (imm4 << 12) | (i << 11) | (imm3 << 8) | imm8;
        if (is_movt) {
            regs[rd] = (regs[rd] & 0x0000FFFFU) | (imm16 << 16);
        } else {
            regs[rd] = imm16;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // Thumb-32 modified immediate data processing
    if ((hw1 & 0xFA00U) == 0xF000U && (hw2 & 0x8000U) == 0) {
        const uint32_t op = (hw1 >> 5) & 0xFU;
        const bool set_flags = (hw1 & (1U << 4)) != 0;
        const uint32_t rn = hw1 & 0xFU;
        const uint32_t rd = (hw2 >> 8) & 0xFU;
        const uint32_t imm12 = (((hw1 >> 10) & 1U) << 11) | (((hw2 >> 12) & 0x7U) << 8) | (hw2 & 0xFFU);
        const bool old_c = (cpsr & CPSR_C) != 0;
        bool carry = old_c;
        const uint32_t rhs = thumb_expand_imm_c(imm12, old_c, carry);
        const uint32_t lhs = regs[rn];
        uint32_t res = 0;
        switch (op) {
        case 0x0:
            res = lhs & rhs;
            if (set_flags)
                set_nzc(res, carry);
            if (rd != 15)
                regs[rd] = res;
            break;
        case 0x1:
            res = lhs & ~rhs;
            if (set_flags)
                set_nzc(res, carry);
            regs[rd] = res;
            break;
        case 0x2:
            res = (rn == 15) ? rhs : (lhs | rhs);
            if (set_flags)
                set_nzc(res, carry);
            regs[rd] = res;
            break;
        case 0x3:
            res = (rn == 15) ? ~rhs : (lhs | ~rhs);
            if (set_flags)
                set_nzc(res, carry);
            regs[rd] = res;
            break;
        case 0x4:
            res = lhs ^ rhs;
            if (set_flags)
                set_nzc(res, carry);
            if (rd != 15)
                regs[rd] = res;
            break;
        case 0x8:
            res = lhs + rhs;
            if (set_flags)
                set_nzcv_add(lhs, rhs, 0, res);
            if (rd != 15)
                regs[rd] = res;
            break;
        case 0xD:
            res = lhs - rhs;
            if (set_flags)
                set_nzcv_sub(lhs, rhs, 1, res);
            if (rd != 15)
                regs[rd] = res;
            break;
        case 0xE:
            res = rhs - lhs;
            if (set_flags)
                set_nzcv_sub(rhs, lhs, 1, res);
            regs[rd] = res;
            break;
        default:
            return StepResult::Undefined;
        }
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // DMB / DSB / ISB
    if ((insn & 0xFFFFFF80U) == 0xF3BF8F00U) {
        regs[arm::REG_PC] = pc + 4U;
        return StepResult::Continue;
    }

    // CP15 MRC / MCR (TPIDRURO / TPIDRURW)
    if ((hw1 & 0xFE00U) == 0xEE00U && ((hw2 >> 8) & 0xFU) == arm::CP15) {
        regs[arm::REG_PC] = pc + 4U;
        return exec_arm_coproc(insn);
    }

    return StepResult::Undefined;
}

void InterpreterCPU::request_stop() {
    stop_requested.store(true, std::memory_order_relaxed);
}

void InterpreterCPU::clear_exclusive() {
    exclusive_valid = false;
}

uint32_t InterpreterCPU::get_reg(uint8_t idx) {
    return regs[idx & 0xFU];
}

void InterpreterCPU::set_reg(uint8_t idx, uint32_t val) {
    regs[idx & 0xFU] = val;
}

uint32_t InterpreterCPU::get_cpsr() {
    return cpsr;
}

void InterpreterCPU::set_cpsr(uint32_t val) {
    cpsr = val;
}

uint32_t InterpreterCPU::get_tpidruro() {
    return tpidruro;
}

void InterpreterCPU::set_tpidruro(uint32_t val) {
    tpidruro = val;
}

uint32_t InterpreterCPU::get_tpidrurw() {
    return tpidrurw;
}

void InterpreterCPU::set_tpidrurw(uint32_t val) {
    tpidrurw = val;
}

float InterpreterCPU::get_float_reg(uint8_t idx) {
    return std::bit_cast<float>(ext_regs[idx & 0x3FU]);
}

void InterpreterCPU::set_float_reg(uint8_t idx, float val) {
    ext_regs[idx & 0x3FU] = std::bit_cast<uint32_t>(val);
}

uint32_t InterpreterCPU::get_fpscr() {
    return fpscr;
}

void InterpreterCPU::set_fpscr(uint32_t val) {
    fpscr = val;
}

CPUContext InterpreterCPU::get_context() {
    CPUContext ctx;
    ctx.cpu_registers = regs;
    ctx.fpu_registers = std::bit_cast<std::array<float, arm::EXT_REG_WORDS>>(ext_regs);
    ctx.cpsr = cpsr;
    ctx.fpscr = fpscr;
    ctx.tpidrurw = tpidrurw;
    return ctx;
}

void InterpreterCPU::set_context(const CPUContext &ctx) {
    regs = ctx.cpu_registers;
    ext_regs = std::bit_cast<std::array<uint32_t, arm::EXT_REG_WORDS>>(ctx.fpu_registers);
    cpsr = ctx.cpsr;
    fpscr = ctx.fpscr;
    tpidrurw = ctx.tpidrurw;
}

void InterpreterCPU::set_log_code(bool log) {
    log_code = log;
}

void InterpreterCPU::set_log_mem(bool log) {
    log_mem = log;
}

bool InterpreterCPU::get_log_mem() {
    return log_mem;
}

void InterpreterCPU::invalidate_jit_cache(Address, size_t) {
    // Interpreter executes directly from guest memory; no JIT cache to invalidate.
}
