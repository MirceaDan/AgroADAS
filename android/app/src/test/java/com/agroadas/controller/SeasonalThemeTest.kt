package com.agroadas.controller

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.Clock
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import kotlin.math.abs

class SeasonalThemeTest {

    @Test
    fun christmasSeasonDateBoundariesAreInclusiveNov15ThroughJan6() {
        // Just before start
        assertFalse(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 11, 14)))
        // Start boundary (inclusive)
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 11, 15)))
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 11, 16)))
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 11, 30)))

        // Entire December
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 12, 1)))
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 12, 25)))
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 12, 31)))

        // Year rollover into early January
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2027, 1, 1)))
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2027, 1, 5)))
        // End boundary (inclusive)
        assertTrue(SeasonalTheme.isChristmasSeason(LocalDate.of(2027, 1, 6)))
        // Just after end
        assertFalse(SeasonalTheme.isChristmasSeason(LocalDate.of(2027, 1, 7)))

        // Mid-year and leap day are inactive
        assertFalse(SeasonalTheme.isChristmasSeason(LocalDate.of(2024, 2, 29)))
        assertFalse(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 6, 15)))
        assertFalse(SeasonalTheme.isChristmasSeason(LocalDate.of(2026, 10, 31)))
    }

    @Test
    fun fullLeapYearHasExactExpectedActiveDayCount() {
        var date = LocalDate.of(2024, 1, 1)
        val end = LocalDate.of(2024, 12, 31)
        var activeDays = 0
        var totalDays = 0
        while (!date.isAfter(end)) {
            if (SeasonalTheme.isChristmasSeason(date)) {
                activeDays++
            }
            totalDays++
            date = date.plusDays(1)
        }
        // Jan 1..6 (6) + Nov 15..30 (16) + Dec 1..31 (31) = 53 days
        assertEquals(366, totalDays)
        assertEquals(53, activeDays)
    }

    @Test
    fun christmasSeasonUsesDeviceLocalDateForClock() {
        // 2026-11-14T23:30:00Z is Nov 14 in UTC (off) but Nov 15 in Asia/Tokyo (on)
        val startBoundaryInstant = Instant.parse("2026-11-14T23:30:00Z")
        assertFalse(SeasonalTheme.isChristmasSeason(Clock.fixed(startBoundaryInstant, ZoneId.of("UTC"))))
        assertTrue(SeasonalTheme.isChristmasSeason(Clock.fixed(startBoundaryInstant, ZoneId.of("Asia/Tokyo"))))

        // 2027-01-06T23:30:00Z is Jan 6 in UTC (on) but Jan 7 in Asia/Tokyo (off)
        val endBoundaryInstant = Instant.parse("2027-01-06T23:30:00Z")
        assertTrue(SeasonalTheme.isChristmasSeason(Clock.fixed(endBoundaryInstant, ZoneId.of("UTC"))))
        assertFalse(SeasonalTheme.isChristmasSeason(Clock.fixed(endBoundaryInstant, ZoneId.of("Asia/Tokyo"))))
    }

    @Test
    fun rendererSeasonalFlagTracksDateProviderAndCleanlyDisablesOutsideRange() {
        val dummyModel = GlbModel(
            primitives = emptyList(),
            centerX = 0f,
            centerY = 0.3f,
            centerZ = 0f,
            radius = 1f
        )
        var currentDate = LocalDate.of(2026, 12, 24)
        val renderer = Tractor3DRenderer(
            model = dummyModel,
            onRenderError = {},
            localDateProvider = { currentDate }
        )

        assertTrue("Expected Christmas theme enabled on Dec 24", renderer.christmasThemeEnabled)

        currentDate = LocalDate.of(2027, 1, 7)
        renderer.refreshSeasonalTheme()
        assertFalse("Expected Christmas theme disabled on Jan 7", renderer.christmasThemeEnabled)

        currentDate = LocalDate.of(2027, 11, 15)
        renderer.refreshSeasonalTheme()
        assertTrue("Expected Christmas theme re-enabled on Nov 15", renderer.christmasThemeEnabled)
    }

    @Test
    fun christmasLightBulbsAnimateSmoothlyWithinUnitRgbBounds() {
        assertTrue("Expected multiple tractor light bulbs", SeasonalTheme.TRACTOR_LIGHT_BULBS.size >= 20)
        val rgbAt0 = FloatArray(3)
        val rgbAt3 = FloatArray(3)
        SeasonalTheme.evaluateBulbColor(0, 0f, rgbAt0)
        SeasonalTheme.evaluateBulbColor(0, 3.0f, rgbAt3)

        for (c in 0..2) {
            assertTrue("Channel $c out of bounds at t=0: ${rgbAt0[c]}", rgbAt0[c] in 0f..1f)
            assertTrue("Channel $c out of bounds at t=3: ${rgbAt3[c]}", rgbAt3[c] in 0f..1f)
        }
        val delta = abs(rgbAt3[0] - rgbAt0[0]) + abs(rgbAt3[1] - rgbAt0[1]) + abs(rgbAt3[2] - rgbAt0[2])
        assertTrue("Expected bulb color to change gently over time, delta=$delta", delta > 0.1f)
    }

    @Test
    fun backgroundSnowFieldAdvancesAndWrapsCleanly() {
        val snow = BackgroundSnowField(count = 32)
        val out = FloatArray(snow.count * 4)
        for (frame in 0 until 200) {
            snow.step(dtSec = 0.05f, timeSec = frame * 0.05f, sizeScale = 1.0f, outBuffer = out)
        }
        for (i in 0 until snow.count) {
            val x = out[i * 4]
            val y = out[i * 4 + 1]
            val size = out[i * 4 + 2]
            val alpha = out[i * 4 + 3]
            assertTrue("Snow x finite and in NDC margin: $x", x.isFinite() && x in -1.2f..1.2f)
            assertTrue("Snow y finite and wrapped: $y", y.isFinite() && y in -1.1f..1.1f)
            assertTrue("Snow size positive: $size", size > 0f)
            assertTrue("Snow alpha subtle: $alpha", alpha in 0.1f..0.6f)
        }
    }
}
